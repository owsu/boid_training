import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GUI } from "three/addons/libs/lil-gui.module.min.js";

// ---------------------------------------------------------------------------
// Seedable RNG (kept — cheap to have, reproducible spawns, easy to delete
// later if you don't care about that).
// ---------------------------------------------------------------------------
function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
let SEED = 1234;
let rand = mulberry32(SEED);

// ---------------------------------------------------------------------------
// Scene / camera / renderer — bare minimum, no sky, no shadows, no postfx.
// ---------------------------------------------------------------------------
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111318);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 10, 20);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 5, 0);
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.2));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
dirLight.position.set(5, 10, 5);
scene.add(dirLight);

// Ground reference — just a grid, no texture loading.
scene.add(new THREE.GridHelper(30, 30, 0x444444, 0x2a2a2a));

// ---------------------------------------------------------------------------
// GUI — flocking params, unchanged tuning knobs from the original.
// ---------------------------------------------------------------------------
const gui = new GUI();
const flockParams = {
    separationRadius: 2.0,
    neighborRadius:   4.0,
    separation: 0.02,
    alignment:  0.05,
    cohesion:   0.005,
    maxSpeed:   0.05,
    BOUNDS:     15,
};
const flockFolder = gui.addFolder('flocking');
flockFolder.add(flockParams, 'separationRadius', 0, 10, 0.1);
flockFolder.add(flockParams, 'neighborRadius',   0, 10, 0.1);
flockFolder.add(flockParams, 'separation', 0, 0.2, 0.001);
flockFolder.add(flockParams, 'alignment',  0, 0.2, 0.001);
flockFolder.add(flockParams, 'cohesion',   0, 0.05, 0.0001);
flockFolder.add(flockParams, 'maxSpeed',   0, 0.2, 0.001);
flockFolder.open();
gui.add({ reset: () => resetSimulation() }, 'reset');

// ---------------------------------------------------------------------------
// Sim config: fixed timestep, decoupled from render rate.
// ---------------------------------------------------------------------------
const FIXED_DT    = 1 / 60;
const SUBSTEP_CAP = 5;

// ---------------------------------------------------------------------------
// Spheres instead of drones — one InstancedMesh, plain standard material.
// ---------------------------------------------------------------------------
const COUNT = 250;
const sphereGeo = new THREE.SphereGeometry(0.15, 12, 12);
const sphereMat = new THREE.MeshStandardMaterial({ color: 0x66ccff, roughness: 0.4, metalness: 0.1 });
const instancedMesh = new THREE.InstancedMesh(sphereGeo, sphereMat, COUNT);
instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
scene.add(instancedMesh);

// ---------------------------------------------------------------------------
// Scratch objects reused every frame (no allocation inside the hot loop).
// ---------------------------------------------------------------------------
const _sep  = new THREE.Vector3();
const _ali  = new THREE.Vector3();
const _coh  = new THREE.Vector3();
const _diff = new THREE.Vector3();
const dummy = new THREE.Object3D();

// Reused spatial-hash grid (cleared each step, not reallocated).
const grid = new Map();
function cellKey(x, y, z) { return x + ',' + y + ',' + z; }

// ---------------------------------------------------------------------------
// Flock state + reset.
// ---------------------------------------------------------------------------
const boids = [];
function resetSimulation() {
    rand = mulberry32(SEED);
    boids.length = 0;
    for (let i = 0; i < COUNT; i++) {
        boids.push({
            position: new THREE.Vector3(
                (rand() - 0.5) * 20,
                rand() * 5 + 2,
                (rand() - 0.5) * 20
            ),
            velocity: new THREE.Vector3(
                (rand() - 0.5) * 0.05,
                (rand() - 0.5) * 0.05,
                (rand() - 0.5) * 0.05
            ),
        });
    }
}
resetSimulation();

// ---------------------------------------------------------------------------
// PHYSICS — same flocking algorithm as the original, pure/render-free.
// ---------------------------------------------------------------------------
function buildGrid(invCell) {
    grid.clear();
    for (let i = 0; i < COUNT; i++) {
        const p = boids[i].position;
        const k = cellKey(Math.floor(p.x * invCell), Math.floor(p.y * invCell), Math.floor(p.z * invCell));
        let cell = grid.get(k);
        if (!cell) { cell = []; grid.set(k, cell); }
        cell.push(i);
    }
}

function stepSimulation(dt) {
    const p = flockParams;
    const cellSize = Math.max(p.separationRadius, p.neighborRadius, 1e-4);
    const invCell  = 1 / cellSize;
    buildGrid(invCell);

    for (let i = 0; i < COUNT; i++) {
        const boid = boids[i];

        _sep.set(0, 0, 0);
        _ali.set(0, 0, 0);
        _coh.set(0, 0, 0);
        let neighborCount = 0;

        const cx = Math.floor(boid.position.x * invCell);
        const cy = Math.floor(boid.position.y * invCell);
        const cz = Math.floor(boid.position.z * invCell);

        for (let ox = -1; ox <= 1; ox++)
        for (let oy = -1; oy <= 1; oy++)
        for (let oz = -1; oz <= 1; oz++) {
            const cell = grid.get(cellKey(cx + ox, cy + oy, cz + oz));
            if (!cell) continue;
            for (let n = 0; n < cell.length; n++) {
                const j = cell[n];
                if (j === i) continue;
                const other = boids[j];
                _diff.copy(boid.position).sub(other.position);
                const distSq = _diff.lengthSq();
                if (distSq === 0) continue;
                const dist = Math.sqrt(distSq);

                if (dist < p.separationRadius) {
                    _sep.addScaledVector(_diff, 1 / distSq);
                }
                if (dist < p.neighborRadius) {
                    _ali.add(other.velocity);
                    _coh.add(other.position);
                    neighborCount++;
                }
            }
        }

        if (neighborCount > 0) {
            _ali.divideScalar(neighborCount).sub(boid.velocity);
            _coh.divideScalar(neighborCount).sub(boid.position);
        }

        boid.velocity
            .addScaledVector(_sep, p.separation)
            .addScaledVector(_ali, p.alignment)
            .addScaledVector(_coh, p.cohesion);

        const speed = boid.velocity.length();
        if (speed > p.maxSpeed) boid.velocity.multiplyScalar(p.maxSpeed / speed);

        boid.position.add(boid.velocity);

        // bounds
        const B = p.BOUNDS;
        if (boid.position.x < -B) { boid.position.x = -B + 0.1; boid.velocity.x = -Math.abs(boid.velocity.x); }
        if (boid.position.x >  B) { boid.position.x =  B - 0.1; boid.velocity.x =  Math.abs(boid.velocity.x); }
        if (boid.position.z < -B) { boid.position.z = -B + 0.1; boid.velocity.z = -Math.abs(boid.velocity.z); }
        if (boid.position.z >  B) { boid.position.z =  B - 0.1; boid.velocity.z =  Math.abs(boid.velocity.z); }
        if (boid.position.y < 2)  { boid.position.y = 2.1;      boid.velocity.y =  Math.abs(boid.velocity.y); }
        if (boid.position.y >  B) { boid.position.y =  B - 0.1; boid.velocity.y = -Math.abs(boid.velocity.y); }
    }
}

// ---------------------------------------------------------------------------
// RENDER SYNC — position only. No rotation, no banking, no color-by-state.
// This is the part you'll most likely replace when you add your own thing.
// ---------------------------------------------------------------------------
function syncInstances() {
    for (let i = 0; i < COUNT; i++) {
        dummy.position.copy(boids[i].position);
        dummy.quaternion.identity();
        dummy.updateMatrix();
        instancedMesh.setMatrixAt(i, dummy.matrix);
    }
    instancedMesh.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Main loop — fixed-timestep accumulator, so physics is deterministic and
// decoupled from render rate.
// ---------------------------------------------------------------------------
let lastTime = performance.now() / 1000;
let accumulator = 0;

function animate(nowMs) {
    const now = nowMs / 1000;
    let frame = now - lastTime;
    lastTime = now;
    if (frame > 0.25) frame = 0.25; // clamp after a tab stall
    accumulator += frame;

    let steps = 0;
    while (accumulator >= FIXED_DT && steps < SUBSTEP_CAP) {
        stepSimulation(FIXED_DT);
        accumulator -= FIXED_DT;
        steps++;
    }

    syncInstances();
    renderer.render(scene, camera);
}
renderer.setAnimationLoop(animate);

window.addEventListener('resize', () => {
    const w = window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h; camera.updateProjectionMatrix();
    renderer.setSize(w, h);
});