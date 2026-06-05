import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { FXAAShader } from 'three/addons/shaders/FXAAShader.js';

function isWebGLAvailable() {
  try {
    const canvas = document.createElement('canvas');
    return !!(window.WebGLRenderingContext &&
      (canvas.getContext('webgl') || canvas.getContext('experimental-webgl')));
  } catch (e) { return false; }
}

let preloaderRemoved = false;
function hidePreloader() {
  if (preloaderRemoved) return;
  preloaderRemoved = true;
  const preloaderEl = document.getElementById('preloader');
  if (preloaderEl) {
    preloaderEl.classList.add('hidden');
    setTimeout(() => {
      const el = document.getElementById('preloader');
      if (el) el.remove();
    }, 900);
  }
}

// Fallback timeout - Forces preloader removal after 5 seconds if something goes wrong
const preloaderFallbackTimeout = setTimeout(() => {
  console.warn('Preloader removal fallback triggered.');
  hidePreloader();
}, 5000);

// Global error handlers
function handleGlobalError(event) {
  console.error('Global JS Error captured:', event.error || event.message);
  hidePreloader();
}
function handleUnhandledRejection(event) {
  console.error('Unhandled Promise Rejection captured:', event.reason);
  hidePreloader();
}
window.addEventListener('error', handleGlobalError);
window.addEventListener('unhandledrejection', handleUnhandledRejection);

if (!isWebGLAvailable()) {
  const fallbackEl = document.getElementById('webglFallback');
  if (fallbackEl) fallbackEl.classList.add('visible');
  hidePreloader();
  clearTimeout(preloaderFallbackTimeout);
  throw new Error('WebGL not available');
}

const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
let reducedMotion = reducedMotionQuery.matches;
function handleReducedMotionChange(e) { reducedMotion = e.matches; }
reducedMotionQuery.addEventListener('change', handleReducedMotionChange);

const COLORS = {
  BG: '#A7FFC9', DARK: '#052e1a', GREEN: '#22c55e',
  MINT: '#86efac', PALE_GREEN: '#d4ffe2', GOLD: '#fde68a',
  CYAN: '#67e8f9', FILL: '#d1fae5'
};
const BLOB = { BASE_RADIUS: 1.8, RADIUS_MOD: 0.35, HEIGHT: 4.5, TUBE_RADIUS: 0.045 };
const FIBER = { LENGTH: 22, MIN_RADIUS: 0.4, RADIUS_GROWTH: 0.9 };
const CRYSTAL = { SCALE: 1.4, TUBE_SHRINK: 0.85 };
const SHARD = { COUNT: 40, BASE_ORBIT: 3.2, TETRA_SIZE: 0.18 };
const MOTE = { COUNT: 160, CONST_R: 4.2 };
const wireCount = 24;
const ribbonCount = 14;
const dummyObj = new THREE.Object3D();
let dummy = dummyObj;
const SCROLL_SMOOTHING = 0.08;
const SNAP_THRESHOLD = 0.0005;

let mouseX = 0, mouseY = 0, targetMouseX = 0, targetMouseY = 0;

// Global state references for GSAP, callbacks and inter-module communications
let sceneLifecycle, scrollTracker, entityCoordinator;
let container, scene, camera, renderer, composer;
let bloomPass, filmPass, fxaaPass;
let envTexture, pmremGenerator;
let dirLight, fillLight, accentLight1, accentLight2, accentLight3;
let coreMaterial, core, innerGlow;
let crystalGroup, crystal, crystalEdges, crystalCore, satellites, satMaterial, crystalMaterial;
let shards, shardMaterial, shardDummy;
let ribbonGroup;
let wireGroup;
let motes, moteMaterial;
let shadowPlaneMaterial, shadowPlane;
let sceneRoot;
let scrollProgress = 0;
let targetScrollProgress = 0;

const SAT_COUNT = 24;
const satData = [];
const shardData = [];
const ribbonOriginalColors = [];
const ribbonPointArrays = [];
const ribbonCurves = [];
const wireLines = [];
const wireNodes = [];
const moteData = [];

const TUBULAR_SEGMENTS = 80;
const RADIAL_SEGMENTS = 5;
const WIRE_SEGMENTS = 80;

const _tmpPos = new THREE.Vector3();
const _tmpNormal = new THREE.Vector3();

const _blobP = new THREE.Vector3();
const _fiberP = new THREE.Vector3();
const _convP = new THREE.Vector3();
const _dissP = new THREE.Vector3();
const _midP = new THREE.Vector3();
const _mid2P = new THREE.Vector3();
const _finalP = new THREE.Vector3();
const _morphColor = new THREE.Color();
const GREEN_COLOR = new THREE.Color(COLORS.GREEN);

const SCENE_Y = 0.15;
const SCENE_Z = 0;
const SHADOW_Y_OFFSET = -2.5;
let SCENE_X = getSceneX();

function updateTubeInPlace(geometry, curve, radius) {
  const positions = geometry.attributes.position;
  const normals = geometry.attributes.normal;
  const uvs = geometry.attributes.uv;
  const frames = curve.computeFrenetFrames(TUBULAR_SEGMENTS, false);
  let idx = 0;
  for (let i = 0; i <= TUBULAR_SEGMENTS; i++) {
    const u = i / TUBULAR_SEGMENTS;
    curve.getPoint(u, _tmpPos);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    for (let j = 0; j <= RADIAL_SEGMENTS; j++) {
      const v = (j / RADIAL_SEGMENTS) * Math.PI * 2;
      const sin = Math.sin(v);
      const cos = -Math.cos(v);
      _tmpNormal.x = cos * N.x + sin * B.x;
      _tmpNormal.y = cos * N.y + sin * B.y;
      _tmpNormal.z = cos * N.z + sin * B.z;
      _tmpNormal.normalize();
      positions.setXYZ(idx,
        _tmpPos.x + radius * _tmpNormal.x,
        _tmpPos.y + radius * _tmpNormal.y,
        _tmpPos.z + radius * _tmpNormal.z
      );
      normals.setXYZ(idx, _tmpNormal.x, _tmpNormal.y, _tmpNormal.z);
      uvs.setXY(idx, u, j / RADIAL_SEGMENTS);
      idx++;
    }
  }
  positions.needsUpdate = true;
  normals.needsUpdate = true;
}

function computeBlobPoint(rIndex, t, time) {
  const baseAngle = t * Math.PI * 2 + (rIndex * Math.PI * 2) / ribbonCount;
  const angle = baseAngle + time * 0.15 + Math.sin(time * 0.4 + t * 3) * 0.25;
  const helixTwist = Math.sin(t * Math.PI * 2 + time * 0.3) * 0.4;
  const radius = BLOB.BASE_RADIUS + Math.sin(t * Math.PI * 3 + time * 0.6) * BLOB.RADIUS_MOD + helixTwist * 0.3;
  const height = (t - 0.5) * BLOB.HEIGHT + Math.sin(t * Math.PI * 2.5 + time * 0.5) * 0.35;
  return new THREE.Vector3(Math.cos(angle) * radius, height, Math.sin(angle) * radius);
}

function computeFiberPoint(rIndex, t, time) {
  const baseAngle = (rIndex * Math.PI * 2) / ribbonCount;
  const wireAngle = baseAngle + time * 0.04 + Math.sin(time * 0.2 + rIndex) * 0.1;
  const wireRadius = FIBER.MIN_RADIUS + t * FIBER.RADIUS_GROWTH + Math.sin(t * 5 + rIndex) * 0.15;
  return new THREE.Vector3(
    Math.cos(wireAngle) * wireRadius,
    -t * FIBER.LENGTH + Math.sin(t * 3 + time * 0.25 + rIndex) * 0.3,
    Math.sin(wireAngle) * wireRadius
  );
}

function computeConvergePoint(rIndex, t, time) {
  const baseAngle = (rIndex * Math.PI * 2) / ribbonCount;
  const spiralAngle = baseAngle + t * Math.PI * 4 + time * 0.3;
  const radius = (1 - t) * 1.2 * (0.3 + Math.sin(time * 0.4 + rIndex) * 0.15);
  const y = (1 - t) * 1.5 + Math.sin(time * 0.5 + rIndex * 0.5) * 0.2;
  return new THREE.Vector3(Math.cos(spiralAngle) * radius, y, Math.sin(spiralAngle) * radius);
}

function computeDissolvePoint() { return new THREE.Vector3(0, 0, 0); }

function getSceneX() {
  const w = window.innerWidth;
  if (w >= 1600) return 6.2;
  if (w >= 1200) return 5.4;
  if (w >= 900) return 4.6;
  return 3.6;
}

function smoothstep(x) {
  x = Math.max(0, Math.min(1, x));
  return x * x * (3 - 2 * x);
}

function lerp(a, b, t) { return a + (b - a) * t; }

// ==========================================
// DEEP MODULES IMPLEMENTATION
// ==========================================

class SceneLifecycle {
  constructor(containerId = 'canvas-container') {
    container = document.getElementById(containerId);
    if (!container) {
      throw new Error(`Container element with ID "${containerId}" not found.`);
    }
    scene = new THREE.Scene();
    scene.background = new THREE.Color(COLORS.BG);
    scene.fog = new THREE.FogExp2(COLORS.BG, 0.035);

    camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.1, 200);
    camera.position.set(0, 0.3, 9.5);

    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));

    bloomPass = new UnrealBloomPass(
      new THREE.Vector2(window.innerWidth, window.innerHeight), 0.45, 0.9, 0.78
    );
    composer.addPass(bloomPass);

    const filmShader = {
      uniforms: {
        tDiffuse: { value: null }, chromaAmount: { value: 0.0006 },
        chromaAngle: { value: 0.0 }, vignetteDarkness: { value: 0.55 },
        vignetteOffset: { value: 1.2 }
      },
      vertexShader: `varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
      fragmentShader: `
        uniform sampler2D tDiffuse; uniform float chromaAmount; uniform float chromaAngle;
        uniform float vignetteDarkness; uniform float vignetteOffset; varying vec2 vUv;
        void main(){
          vec2 offset = chromaAmount * vec2(cos(chromaAngle), sin(chromaAngle));
          vec4 cr = texture2D(tDiffuse, vUv + offset);
          vec4 cga = texture2D(tDiffuse, vUv);
          vec4 cb = texture2D(tDiffuse, vUv - offset);
          vec4 color = vec4(cr.r, cga.g, cb.b, cga.a);
          vec2 uv = (vUv - vec2(0.5)) * vec2(vignetteOffset);
          color.rgb *= 1.0 - dot(uv, uv) * vignetteDarkness;
          gl_FragColor = color;
        }`
    };
    filmPass = new ShaderPass(filmShader);
    composer.addPass(filmPass);

    fxaaPass = new ShaderPass(FXAAShader);
    this.updateFxaaResolution();
    composer.addPass(fxaaPass);

    pmremGenerator = new THREE.PMREMGenerator(renderer);
    envTexture = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTexture;

    scene.add(new THREE.AmbientLight(0xffffff, 0.55));

    dirLight = new THREE.DirectionalLight(0xffffff, 2.4);
    dirLight.position.set(3, 9, 5);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.set(2048, 2048);
    dirLight.shadow.camera.left = -4; dirLight.shadow.camera.right = 4;
    dirLight.shadow.camera.top = 4; dirLight.shadow.camera.bottom = -4;
    dirLight.shadow.camera.near = 0.5; dirLight.shadow.camera.far = 20;
    dirLight.shadow.bias = -0.0005; dirLight.shadow.normalBias = 0.02;
    dirLight.shadow.radius = 12;
    scene.add(dirLight); scene.add(dirLight.target);

    fillLight = new THREE.DirectionalLight(0xd1fae5, 0.65);
    fillLight.position.set(-7, 5, -5);
    scene.add(fillLight);

    accentLight1 = new THREE.PointLight(0x86efac, 2.5, 14);
    accentLight1.position.set(4, 2.5, 3); scene.add(accentLight1);
    accentLight2 = new THREE.PointLight(0x67e8f9, 1.8, 11);
    accentLight2.position.set(-3, -1.5, 4); scene.add(accentLight2);
    accentLight3 = new THREE.PointLight(0xfde68a, 1.4, 9);
    accentLight3.position.set(0, 4, -3); scene.add(accentLight3);

    SCENE_X = getSceneX();

    shadowPlaneMaterial = new THREE.ShadowMaterial({ opacity: 0.18, color: COLORS.DARK });
    shadowPlane = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), shadowPlaneMaterial);
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.set(SCENE_X, SCENE_Y + SHADOW_Y_OFFSET, SCENE_Z);
    shadowPlane.receiveShadow = true;
    scene.add(shadowPlane);

    this.updateLightPosition();

    sceneRoot = new THREE.Group();
    scene.add(sceneRoot);

    this.onResize = this.onResize.bind(this);
    window.addEventListener('resize', this.onResize);
  }

  updateFxaaResolution() {
    if (fxaaPass && fxaaPass.uniforms && fxaaPass.uniforms['resolution'] && renderer) {
      fxaaPass.uniforms['resolution'].value.x = 1 / (window.innerWidth * renderer.getPixelRatio());
      fxaaPass.uniforms['resolution'].value.y = 1 / (window.innerHeight * renderer.getPixelRatio());
    }
  }

  updateLightPosition() {
    if (dirLight) {
      dirLight.position.set(SCENE_X + 3, SCENE_Y + 8, SCENE_Z + 5);
      if (dirLight.target) dirLight.target.position.set(SCENE_X, SCENE_Y, SCENE_Z);
    }
    if (shadowPlane) {
      shadowPlane.position.set(SCENE_X, SCENE_Y + SHADOW_Y_OFFSET, SCENE_Z);
    }
  }

  onResize() {
    if (camera) {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
    }
    if (renderer) renderer.setSize(window.innerWidth, window.innerHeight);
    if (composer) composer.setSize(window.innerWidth, window.innerHeight);
    this.updateFxaaResolution();
    if (bloomPass) {
      bloomPass.resolution.set(window.innerWidth, window.innerHeight);
    }
    const newSceneX = getSceneX();
    if (newSceneX !== SCENE_X) {
      SCENE_X = newSceneX;
      if (sceneRoot) sceneRoot.position.x = SCENE_X;
      if (wireGroup) wireGroup.position.x = SCENE_X;
      if (crystalGroup) crystalGroup.position.x = SCENE_X;
      if (shards) shards.position.x = SCENE_X;
      this.updateLightPosition();
    }
    generateArcCapsules();
  }

  update(t, dt, p1, p2, p3, reducedMotion, mouseX, mouseY) {
    const camX = mouseX * 0.6;
    const camY = 0.3 + mouseY * 0.3 - p1 * 6 + p2 * 2.5 + p3 * 1.2;
    const camZ = 9.5 - p1 * 1.5 + p2 * 3 + p3 * 2;
    camera.position.set(camX, camY, camZ);
    const lookY = SCENE_Y - p1 * 5 + p2 * 0.5 + p3 * 0.3;
    camera.lookAt(SCENE_X - p1 * 0.3 + p2 * 0.1, lookY, SCENE_Z);

    const breathe = reducedMotion ? 0 : ((Math.sin(t * 0.4) * 0.018 + Math.sin(t * 0.22) * 0.012) * (1 - p1 * 0.85));
    const blobScale = Math.max(0.01, 1 + breathe - p1 * 0.1);
    sceneRoot.scale.set(blobScale, blobScale, blobScale);
    sceneRoot.position.x = SCENE_X;
    sceneRoot.position.y = SCENE_Y - p1 * 5 + p2 * 0.3 + p3 * 0.2;
    const blobRotY = (reducedMotion ? 0 : t * 0.06) + (reducedMotion ? 0 : Math.sin(t * 0.12) * 0.08);
    sceneRoot.rotation.y = blobRotY + p1 * Math.PI * 0.4;
    sceneRoot.rotation.x = 0;
    sceneRoot.rotation.z = 0;

    const shadowOpacity = (1 - smoothstep(p1)) * 0.18;
    shadowPlaneMaterial.opacity = shadowOpacity;

    accentLight1.position.x = 4 + (reducedMotion ? 0 : Math.sin(t * 0.32) * 1.6);
    accentLight1.position.y = 2.5 + (reducedMotion ? 0 : Math.cos(t * 0.24) * 1.2) - p1 * 5 + p2 * 3 + p3 * 1;
    accentLight1.position.z = 3 + (reducedMotion ? 0 : Math.sin(t * 0.28) * 0.9);
    accentLight1.intensity = 2.5 + p2 * 1.5 + p3 * 0.5;

    accentLight2.position.x = -3 + (reducedMotion ? 0 : Math.cos(t * 0.28) * 1.4);
    accentLight2.position.y = -1.5 + (reducedMotion ? 0 : Math.sin(t * 0.36) * 1) - p1 * 5 + p2 * 3 + p3 * 1;
    accentLight2.position.z = 4 + (reducedMotion ? 0 : Math.sin(t * 0.3) * 0.8);
    accentLight2.intensity = 1.8 + p2 * 1.2 + p3 * 0.4;

    accentLight3.position.x = (reducedMotion ? 0 : Math.sin(t * 0.2) * 2.2);
    accentLight3.position.y = 4 + (reducedMotion ? 0 : Math.cos(t * 0.3) * 0.9) - p1 * 5 + p2 * 3 + p3 * 1;
    accentLight3.intensity = 1.4 + p2 * 1.5 + p3 * 0.8;

    filmPass.uniforms.chromaAngle.value = reducedMotion ? 0 : t * 0.4;
    filmPass.uniforms.chromaAmount.value = reducedMotion
      ? 0.0003
      : 0.0006 + Math.sin(t * 0.7) * 0.0002 + p1 * 0.0012 + p2 * 0.0008 + p3 * 0.0005;
    bloomPass.strength = reducedMotion
      ? 0.3
      : (0.45 + p1 * 0.2 + p2 * 0.4 + p3 * 0.25);
  }

  render() {
    composer.render();
  }

  dispose() {
    window.removeEventListener('resize', this.onResize);
    if (envTexture) envTexture.dispose();
    pmremGenerator.dispose();
    scene.traverse(obj => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
        materials.forEach(m => {
          Object.values(m).forEach(v => {
            if (v && typeof v === 'object' && typeof v.dispose === 'function') v.dispose();
          });
          m.dispose();
        });
      }
    });
    composer.passes.forEach(pass => { if (pass.dispose) pass.dispose(); });
    if (composer.renderTarget1) composer.renderTarget1.dispose();
    if (composer.renderTarget2) composer.renderTarget2.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    if (renderer.domElement && renderer.domElement.parentNode) {
      renderer.domElement.parentNode.removeChild(renderer.domElement);
    }
  }
}

class ScrollTracker {
  constructor(smoothing = 0.08, snapThreshold = 0.0005) {
    this.smoothing = smoothing;
    this.snapThreshold = snapThreshold;
    
    // Register GSAP ScrollTrigger if available
    if (typeof gsap !== 'undefined' && typeof ScrollTrigger !== 'undefined') {
      gsap.registerPlugin(ScrollTrigger);
    }

    // Initialize Lenis for momentum smooth scrolling
    if (typeof Lenis !== 'undefined' && !reducedMotion) {
      this.lenis = new Lenis({
        duration: 1.2,
        easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)), // smooth exponential out
        orientation: 'vertical',
        gestureOrientation: 'vertical',
        smoothWheel: true,
        wheelMultiplier: 1,
        smoothTouch: false,
        touchMultiplier: 2,
        infinite: false,
      });

      // Synchronize Lenis with GSAP ScrollTrigger
      this.lenis.on('scroll', () => {
        ScrollTrigger.update();
      });

      // Integrate Lenis rendering with GSAP ticker for performance and perfect sync
      this.gsapTickerCallback = (time) => {
        this.lenis.raf(time * 1000); // convert seconds to ms
      };
      gsap.ticker.add(this.gsapTickerCallback);
      gsap.ticker.lagSmoothing(0);
    }

    this.updateScrollProgress = this.updateScrollProgress.bind(this);
    window.addEventListener('scroll', this.updateScrollProgress, { passive: true });
    this.updateScrollProgress();
  }

  updateScrollProgress() {
    const scrollTop = window.scrollY || window.pageYOffset;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    targetScrollProgress = docHeight > 0 ? Math.min(1, Math.max(0, scrollTop / docHeight)) : 0;
  }

  update(dt, reducedMotion) {
    if (this.lenis && !reducedMotion) {
      // Lenis manages smooth scroll position LERPing already.
      // Set scrollProgress directly to targetScrollProgress for perfect lockstep sync.
      scrollProgress = targetScrollProgress;
    } else {
      // Fallback LERPing for environments where Lenis is disabled (e.g. reduced motion)
      const smoothingVal = reducedMotion ? 1 : (1 - Math.pow(1 - this.smoothing, dt * 60));
      scrollProgress += (targetScrollProgress - scrollProgress) * smoothingVal;
      if (Math.abs(targetScrollProgress - scrollProgress) < this.snapThreshold) {
        scrollProgress = targetScrollProgress;
      }
    }
  }

  getProgress() {
    return scrollProgress;
  }

  getPhases() {
    const p1 = smoothstep(Math.min(1, scrollProgress * 3));
    const p2 = smoothstep(Math.max(0, Math.min(1, (scrollProgress - 0.28) * 3.2)));
    const p3 = smoothstep(Math.max(0, Math.min(1, (scrollProgress - 0.55) * 3)));
    return { p1, p2, p3 };
  }

  scrollToTop() {
    if (this.lenis) {
      this.lenis.scrollTo(0);
    } else {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }

  dispose() {
    window.removeEventListener('scroll', this.updateScrollProgress);
    if (this.lenis) {
      gsap.ticker.remove(this.gsapTickerCallback);
      this.lenis.destroy();
      this.lenis = null;
    }
  }
}

class EntityCoordinator {
  constructor() {
    this.entities = [];
  }

  register(entity) {
    this.entities.push(entity);
  }

  update(time, p1, p2, p3, reducedMotion) {
    for (let i = 0; i < this.entities.length; i++) {
      this.entities[i].update(time, p1, p2, p3, reducedMotion);
    }
  }

  dispose() {
    for (let i = 0; i < this.entities.length; i++) {
      this.entities[i].dispose();
    }
    this.entities = [];
  }
}

// ==========================================
// VISUAL ENTITY ADAPTERS
// ==========================================

class CoreEntity {
  constructor() {
    coreMaterial = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(COLORS.PALE_GREEN),
      emissive: new THREE.Color(COLORS.GREEN), emissiveIntensity: 0.8,
      transmission: 0.6, thickness: 1.5, roughness: 0.15, metalness: 0.1, ior: 1.5,
      transparent: true, opacity: 0.85, envMapIntensity: 1.2,
      clearcoat: 0.8, clearcoatRoughness: 0.1
    });
    core = new THREE.Mesh(new THREE.IcosahedronGeometry(0.9, 4), coreMaterial);
    core.castShadow = true; core.receiveShadow = true;

    innerGlow = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.55, 3),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(COLORS.MINT), transparent: true, opacity: 0.9 })
    );
  }

  update(t, p1, p2, p3, reducedMotion) {
    const corePulse = reducedMotion ? 1 : (1 + Math.sin(t * 0.8) * 0.04);
    const coreScale = Math.max(0.001, corePulse * (1 - p1 * 0.3) * (1 - p2 * 0.85));
    core.scale.set(coreScale, coreScale, coreScale);
    if (!reducedMotion) {
      core.rotation.y = t * 0.2;
      core.rotation.x = t * 0.15;
    }

    const igScale = Math.max(0.001, coreScale * 0.95);
    innerGlow.scale.set(igScale, igScale, igScale);

    coreMaterial.emissiveIntensity =
      (0.7 + (reducedMotion ? 0 : Math.sin(t * 0.8) * 0.3)) * (1 - p2 * 0.9);
  }

  dispose() {}
}

class RibbonEntity {
  constructor() {
    ribbonGroup = new THREE.Group();
    const ribbonCountLocal = 14; // Matches ribbonCount in script context
    for (let r = 0; r < ribbonCountLocal; r++) {
      const points = [];
      for (let i = 0; i <= TUBULAR_SEGMENTS; i++) {
        const t = i / TUBULAR_SEGMENTS;
        const baseAngle = t * Math.PI * 2 + (r * Math.PI * 2) / ribbonCountLocal;
        const helixTwist = Math.sin(t * Math.PI * 2) * 0.4;
        const radius = BLOB.BASE_RADIUS + Math.sin(t * Math.PI * 3) * BLOB.RADIUS_MOD + helixTwist * 0.3;
        const height = (t - 0.5) * BLOB.HEIGHT + Math.sin(t * Math.PI * 2.5) * 0.3;
        points.push(new THREE.Vector3(Math.cos(baseAngle) * radius, height, Math.sin(baseAngle) * radius));
      }
      ribbonPointArrays.push(points);
      const curve = new THREE.CatmullRomCurve3(points, false, 'catmullrom', 0.5);
      ribbonCurves.push(curve);

      const hue = 0.38 + (r / ribbonCountLocal) * 0.04;
      const ribbonColor = new THREE.Color().setHSL(hue, 0.55, 0.78);
      ribbonOriginalColors.push(ribbonColor.clone());

      const tubeMaterial = new THREE.MeshPhysicalMaterial({
        color: ribbonColor, transmission: 0.94, thickness: 0.4,
        roughness: 0.06, metalness: 0, ior: 1.52,
        attenuationColor: new THREE.Color(COLORS.GREEN), attenuationDistance: 0.9,
        transparent: true, opacity: 0.92, envMapIntensity: 1.6,
        clearcoat: 0.75, clearcoatRoughness: 0.04,
        iridescence: 0.5, iridescenceIOR: 1.38, side: THREE.DoubleSide
      });

      const geo = new THREE.TubeGeometry(curve, TUBULAR_SEGMENTS, BLOB.TUBE_RADIUS, RADIAL_SEGMENTS, false);
      const tube = new THREE.Mesh(geo, tubeMaterial);
      tube.castShadow = true; tube.receiveShadow = false;
      tube.frustumCulled = false; tube.userData = { index: r };
      ribbonGroup.add(tube);
    }
  }

  update(t, p1, p2, p3, reducedMotion) {
    const ribbonCountLocal = 14;
    const center = (ribbonCountLocal - 1) / 2;
    ribbonGroup.children.forEach((tube, rIndex) => {
      const distFromCenter = Math.abs(rIndex - center) / center;
      const staggerDelay = distFromCenter * 0.2;
      const remap1 = (p1 - staggerDelay) / Math.max(0.001, 1 - staggerDelay);
      const localP1 = smoothstep(Math.max(0, Math.min(1, remap1)));
      const remap2 = (p2 - staggerDelay * 0.5) / Math.max(0.001, 1 - staggerDelay * 0.5);
      const localP2 = smoothstep(Math.max(0, Math.min(1, remap2)));
      const remap3 = (p3 - staggerDelay * 0.3) / Math.max(0.001, 1 - staggerDelay * 0.3);
      const localP3 = smoothstep(Math.max(0, Math.min(1, remap3)));
      const points = ribbonPointArrays[rIndex];

      for (let i = 0; i < points.length; i++) {
        const u = i / (points.length - 1);
        _blobP.copy(computeBlobPoint(rIndex, u, t));
        _fiberP.copy(computeFiberPoint(rIndex, u, t));
        _convP.copy(computeConvergePoint(rIndex, u, t));
        _dissP.copy(computeDissolvePoint());
        _midP.lerpVectors(_blobP, _fiberP, localP1);
        _mid2P.lerpVectors(_midP, _convP, localP2);
        _finalP.lerpVectors(_mid2P, _dissP, localP3);
        points[i].copy(_finalP);
      }

      ribbonCurves[rIndex].updateArcLengths();
      const tubeRadius = Math.max(0.003,
        BLOB.TUBE_RADIUS * (1 - localP1 * 0.7) * (1 - localP2 * CRYSTAL.TUBE_SHRINK) * (1 - localP3 * 0.95)
      );
      updateTubeInPlace(tube.geometry, ribbonCurves[rIndex], tubeRadius);
      _morphColor.copy(ribbonOriginalColors[rIndex]);
      _morphColor.lerp(GREEN_COLOR, localP1 * 0.4);
      tube.material.color.copy(_morphColor);
      tube.material.opacity = 0.92 * (1 - localP1 * 0.3) * (1 - localP2 * 0.92) * (1 - localP3);
    });
  }

  dispose() {}
}

class WireEntity {
  constructor() {
    wireGroup = new THREE.Group();
    for (let w = 0; w < wireCount; w++) {
      const positions = new Float32Array((WIRE_SEGMENTS + 1) * 3);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const material = new THREE.LineBasicMaterial({
        color: new THREE.Color().setHSL(0.38 + (w / wireCount) * 0.06, 0.55, 0.5),
        transparent: true, opacity: 0
      });
      const line = new THREE.Line(geometry, material);
      line.frustumCulled = false;
      line.userData = {
        baseAngle: (w / wireCount) * Math.PI * 2 + Math.random() * 0.3,
        baseRadius: 0.6 + Math.random() * 1.6,
        phase: Math.random() * Math.PI * 2,
        speed: 0.25 + Math.random() * 0.35,
        sway: 0.15 + Math.random() * 0.45,
        length: 14 + Math.random() * 10
      };
      wireLines.push(line);
      wireGroup.add(line);

      const nodeMat = new THREE.MeshBasicMaterial({ color: 0x86efac, transparent: true, opacity: 0 });
      const node = new THREE.Mesh(new THREE.SphereGeometry(0.05, 8, 8), nodeMat);
      node.userData = { wireIndex: w, progress: Math.random(), speed: 0.15 + Math.random() * 0.25 };
      wireNodes.push(node);
      wireGroup.add(node);
    }
  }

  update(t, p1, p2, p3, reducedMotion) {
    wireGroup.position.x = SCENE_X;
    wireGroup.position.y = sceneRoot.position.y;
    wireGroup.rotation.y = sceneRoot.rotation.y * 0.3;

    const wirePhaseVisibility = smoothstep(p1) * (1 - smoothstep(p2));
    wireLines.forEach((line, w) => {
      const { baseAngle, baseRadius, phase, speed, sway, length } = line.userData;
      const positions = line.geometry.attributes.position;
      for (let i = 0; i <= WIRE_SEGMENTS; i++) {
        const u = i / WIRE_SEGMENTS;
        const angle = baseAngle + t * speed * 0.1 + Math.sin(u * 2 + phase) * 0.2;
        const r = baseRadius * (0.4 + u * 0.8) * (1 - smoothstep(p2) * 0.8);
        const x = Math.cos(angle) * r + Math.sin(u * 4 + t * 0.4 + phase) * sway * u;
        const y = -u * length * smoothstep(p1) * (1 - smoothstep(p2)) + Math.sin(u * 5 + t * 0.3 + phase) * 0.3 * u;
        const z = Math.sin(angle) * r + Math.cos(u * 3 + t * 0.25 + phase) * sway * u;
        positions.setXYZ(i, x, y, z);
      }
      positions.needsUpdate = true;
      line.material.opacity = wirePhaseVisibility * 0.5;
    });

    wireNodes.forEach((node) => {
      node.userData.progress = (node.userData.progress + node.userData.speed * 0.01) % 1;
      const edgeFade = Math.min(node.userData.progress, 1 - node.userData.progress) * 4;
      const line = wireLines[node.userData.wireIndex];
      const positions = line.geometry.attributes.position;
      const idx = Math.floor(node.userData.progress * WIRE_SEGMENTS);
      node.position.set(positions.getX(idx), positions.getY(idx), positions.getZ(idx));
      node.material.opacity = wirePhaseVisibility * 0.8 * Math.min(1, edgeFade);
      node.scale.setScalar(0.6 + Math.sin(t * 3 + node.userData.wireIndex) * 0.4);
    });
  }

  dispose() {}
}

class CrystalEntity {
  constructor() {
    crystalGroup = new THREE.Group();
    crystalMaterial = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#e6fff0'), transmission: 0.95, thickness: 2.2,
      roughness: 0.05, metalness: 0, ior: 1.55,
      attenuationColor: new THREE.Color(COLORS.GREEN), attenuationDistance: 0.8,
      transparent: true, opacity: 0.95, envMapIntensity: 2,
      clearcoat: 1, clearcoatRoughness: 0.02,
      iridescence: 1, iridescenceIOR: 1.5, side: THREE.DoubleSide
    });
    crystal = new THREE.Mesh(new THREE.IcosahedronGeometry(CRYSTAL.SCALE, 1), crystalMaterial);
    crystal.castShadow = false; crystal.receiveShadow = true;
    crystalGroup.add(crystal);

    const tempIcoGeom = new THREE.IcosahedronGeometry(1.42, 1);
    const tempEdgesGeom = new THREE.EdgesGeometry(tempIcoGeom, 15);
    crystalEdges = new THREE.LineSegments(
      tempEdgesGeom,
      new THREE.LineBasicMaterial({ color: 0x052e1a, transparent: true, opacity: 0 })
    );
    tempIcoGeom.dispose();
    crystalGroup.add(crystalEdges);

    crystalCore = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.6, 3),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(COLORS.GOLD), transparent: true, opacity: 0 })
    );
    crystalGroup.add(crystalCore);

    const satGeometry = new THREE.SphereGeometry(0.05, 8, 8);
    satMaterial = new THREE.MeshBasicMaterial({ color: 0x86efac, transparent: true, opacity: 0 });
    satellites = new THREE.InstancedMesh(satGeometry, satMaterial, SAT_COUNT);
    for (let i = 0; i < SAT_COUNT; i++) {
      satData.push({
        radius: 2.2 + Math.random() * 1.4, speed: 0.15 + Math.random() * 0.25,
        phase: Math.random() * Math.PI * 2,
        inclination: (Math.random() - 0.5) * Math.PI * 0.6,
        eccentricity: 0.8 + Math.random() * 0.4
      });
    }
    crystalGroup.add(satellites);
    crystalGroup.scale.set(0.001, 0.001, 0.001);
  }

  update(t, p1, p2, p3, reducedMotion) {
    crystalGroup.position.x = SCENE_X;
    crystalGroup.position.y = sceneRoot.position.y + p2 * 5.5;
    crystalGroup.rotation.y = 0;

    const crystalReveal = smoothstep(p2);
    const crystalDissolve = smoothstep(p3);
    const crystalScale = Math.max(0.001, crystalReveal * (1 - crystalDissolve * 0.98));
    crystalGroup.scale.set(crystalScale, crystalScale, crystalScale);

    if (crystalScale > 0.01) {
      crystal.rotation.y = t * 0.15;
      crystal.rotation.x = Math.sin(t * 0.1) * 0.3 + 0.3;
      crystal.rotation.z = Math.cos(t * 0.08) * 0.2;
      const crystalBreathe = reducedMotion ? 1 : (1 + Math.sin(t * 0.6) * 0.04);
      crystal.scale.set(crystalBreathe, crystalBreathe, crystalBreathe);
      crystalEdges.rotation.copy(crystal.rotation);
      crystalEdges.scale.copy(crystal.scale);
      crystalEdges.material.opacity = crystalReveal * (1 - crystalDissolve) * 0.35;
      crystalCore.rotation.y = -t * 0.2;
      crystalCore.rotation.x = t * 0.15;
      const coreBreathe = reducedMotion ? 1 : (1 + Math.sin(t * 0.9) * 0.15);
      crystalCore.scale.set(coreBreathe, coreBreathe, coreBreathe);
      crystalCore.material.opacity = crystalReveal * (1 - crystalDissolve) * 0.85;
      satMaterial.opacity = crystalReveal * (1 - crystalDissolve) * 0.9;
      const satDummyLocal = new THREE.Object3D();
      for (let i = 0; i < SAT_COUNT; i++) {
        const s = satData[i];
        const st = t * s.speed + s.phase;
        const r = s.radius;
        satDummyLocal.position.set(
          Math.cos(st) * r * s.eccentricity,
          Math.sin(st) * r * 0.6 + Math.sin(s.inclination) * r * 0.3,
          Math.sin(st) * r
        );
        const sc = reducedMotion ? 0.8 : (0.6 + Math.sin(st * 2) * 0.4);
        satDummyLocal.scale.setScalar(sc);
        satDummyLocal.updateMatrix();
        satellites.setMatrixAt(i, satDummyLocal.matrix);
      }
      satellites.instanceMatrix.needsUpdate = true;
      crystalMaterial.iridescence = reducedMotion ? 0.9 : (0.8 + Math.sin(t * 0.5) * 0.2);
    }
  }

  dispose() {}
}

class ShardEntity {
  constructor() {
    const shardGeometry = new THREE.TetrahedronGeometry(SHARD.TETRA_SIZE, 0);
    shardMaterial = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#e6fff0'), transmission: 0.92, thickness: 1.2,
      roughness: 0.06, metalness: 0, ior: 1.52,
      attenuationColor: new THREE.Color(COLORS.GREEN), attenuationDistance: 1,
      transparent: true, opacity: 0, envMapIntensity: 1.8,
      clearcoat: 0.9, clearcoatRoughness: 0.05,
      iridescence: 1, iridescenceIOR: 1.45, side: THREE.DoubleSide
    });
    shards = new THREE.InstancedMesh(shardGeometry, shardMaterial, SHARD.COUNT);
    shards.castShadow = false; shards.frustumCulled = false;

    for (let i = 0; i < SHARD.COUNT; i++) {
      shardData.push({
        orbitAngle: (i / SHARD.COUNT) * Math.PI * 2 + (Math.random() - 0.5) * 0.4,
        orbitRadius: SHARD.BASE_ORBIT + (i % 4) * 0.35 + (Math.random() - 0.5) * 0.4,
        yOffset: (Math.random() - 0.5) * 2.2,
        rotSpeed: (Math.random() - 0.5) * 1.8,
        orbitSpeed: 0.08 + Math.random() * 0.12,
        scale: 0.5 + Math.random() * 1.3,
        phase: Math.random() * Math.PI * 2,
        tiltX: (Math.random() - 0.5) * Math.PI,
        tiltY: (Math.random() - 0.5) * Math.PI,
        tiltZ: (Math.random() - 0.5) * Math.PI
      });
    }
    shardDummy = new THREE.Object3D();
  }

  update(t, p1, p2, p3, reducedMotion) {
    shards.position.x = SCENE_X;
    shards.position.y = sceneRoot.position.y + p2 * 5.5 + p3 * 0.2;

    shardMaterial.opacity = smoothstep(p3) * 0.95;
    if (smoothstep(p3) > 0.01) {
      for (let i = 0; i < SHARD.COUNT; i++) {
        const s = shardData[i];
        const st = t * s.orbitSpeed + s.phase;
        const angle = s.orbitAngle + st;
        const r = s.orbitRadius;
        const yOsc = reducedMotion ? 0 : Math.sin(t * 0.4 + s.phase) * 0.35;
        shardDummy.position.set(Math.cos(angle) * r, s.yOffset + yOsc, Math.sin(angle) * r);
        shardDummy.rotation.set(
          s.tiltX + t * s.rotSpeed * 0.5,
          s.tiltY + t * s.rotSpeed * 0.7,
          s.tiltZ + t * s.rotSpeed * 0.3
        );
        const shardScale = s.scale * smoothstep(p3) * (reducedMotion ? 1 : (0.85 + Math.sin(t * 1.5 + s.phase) * 0.15));
        shardDummy.scale.setScalar(shardScale);
        shardDummy.updateMatrix();
        shards.setMatrixAt(i, shardDummy.matrix);
      }
      shards.instanceMatrix.needsUpdate = true;
      shards.rotation.y = t * 0.05;
    }
  }

  dispose() {}
}

class MoteEntity {
  constructor() {
    moteMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(COLORS.PALE_GREEN), transparent: true, opacity: 0.9
    });
    motes = new THREE.InstancedMesh(new THREE.SphereGeometry(0.02, 6, 6), moteMaterial, MOTE.COUNT);
    motes.frustumCulled = false;

    const PHI_GOLDEN = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < MOTE.COUNT; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = 2.2 + Math.random() * 2.8;
      const fibY = 1 - (i / (MOTE.COUNT - 1)) * 2;
      const fibR = Math.sqrt(1 - fibY * fibY);
      const fibTheta = PHI_GOLDEN * i;
      const CONST_R = MOTE.CONST_R + (i % 7) * 0.35;
      moteData.push({
        theta, phi, radius: r, speed: 0.08 + Math.random() * 0.25,
        phase: Math.random() * Math.PI * 2, drift: (Math.random() - 0.5) * 0.3,
        armX: Math.cos(fibTheta) * fibR * CONST_R,
        armY: fibY * CONST_R * 0.9,
        armZ: Math.sin(fibTheta) * fibR * CONST_R,
        twinklePhase: Math.random() * Math.PI * 2
      });
    }
  }

  update(t, p1, p2, p3, reducedMotion) {
    for (let i = 0; i < MOTE.COUNT; i++) {
      const p = moteData[i];
      const mt = t * p.speed + p.phase;
      const theta = p.theta + mt * 0.2;
      const phi = p.phi + Math.sin(mt * 0.3) * 0.15;
      const r = p.radius + Math.sin(mt * 0.6) * 0.25;
      const bx = r * Math.sin(phi) * Math.cos(theta);
      const by = r * Math.cos(phi) + p.drift * Math.sin(mt);
      const bz = r * Math.sin(phi) * Math.sin(theta);
      const fx = bx * 0.3;
      const fy = by - smoothstep(p1) * 12 * (Math.abs(Math.cos(phi)) + 0.3);
      const fz = bz * 0.3;
      const ax = p.armX + (reducedMotion ? 0 : Math.sin(mt * 0.4 + i) * 0.2);
      const ay = p.armY + (reducedMotion ? 0 : Math.cos(mt * 0.3 + i) * 0.2);
      const az = p.armZ + (reducedMotion ? 0 : Math.sin(mt * 0.35 + i * 0.5) * 0.2);
      const widerScale = 1.3;
      const cx = ax * widerScale;
      const cy = ay * 0.9;
      const cz = az * widerScale;
      const mx = lerp(bx, fx, p1);
      const my = lerp(by, fy, p1);
      const mz = lerp(bz, fz, p1);
      const nx = lerp(mx, ax, p2);
      const ny = lerp(my, ay, p2);
      const nz = lerp(mz, az, p2);
      const x = lerp(nx, cx, p3);
      const y = lerp(ny, cy, p3);
      const z = lerp(nz, cz, p3);
      const twinkle = reducedMotion ? 0.8 : (0.5 + Math.sin(t * 2 + p.twinklePhase) * 0.5);
      const scale = Math.max(0.01,
        (0.5 + Math.sin(mt * 2 + p.phase) * 0.5) *
        (1 - smoothstep(p1) * 0.4) *
        (1 + smoothstep(p2) * 0.4) *
        (1 - p2 * 0.3 + p2 * twinkle * 0.5) *
        (1 + p3 * 0.15)
      );
      dummy.position.set(x, y, z);
      dummy.scale.set(scale, scale, scale);
      dummy.updateMatrix();
      motes.setMatrixAt(i, dummy.matrix);
    }
    motes.instanceMatrix.needsUpdate = true;
    moteMaterial.opacity = 0.9 * (1 - smoothstep(p1) * 0.4) * (1 + smoothstep(p2) * 0.1);
  }

  dispose() {}
}

// ==========================================
// DEEP MODULE INITIALIZATION
// ==========================================

let freqInterval = null;
let clockInterval = null;

try {
  // Instantiate visual setup via SceneLifecycle
  sceneLifecycle = new SceneLifecycle('canvas-container');

  // Instantiate Scroll State machine
  scrollTracker = new ScrollTracker(SCROLL_SMOOTHING, SNAP_THRESHOLD);

  // Initialize visual entities coordinator
  entityCoordinator = new EntityCoordinator();

  entityCoordinator.register(new CoreEntity());
  entityCoordinator.register(new RibbonEntity());
  entityCoordinator.register(new WireEntity());
  entityCoordinator.register(new CrystalEntity());
  entityCoordinator.register(new ShardEntity());
  entityCoordinator.register(new MoteEntity());

  // Structure setup (Three.js group nesting)
  if (sceneRoot) {
    if (ribbonGroup) sceneRoot.add(ribbonGroup);
    if (motes) sceneRoot.add(motes);
    if (core) sceneRoot.add(core);
    if (innerGlow) sceneRoot.add(innerGlow);
    sceneRoot.position.set(SCENE_X, SCENE_Y, SCENE_Z);
    sceneRoot.scale.set(0.001, 0.001, 0.001);
  }

  if (scene) {
    if (wireGroup) scene.add(wireGroup);
    if (crystalGroup) scene.add(crystalGroup);
    if (shards) scene.add(shards);
  }

  if (core) core.scale.set(0.001, 0.001, 0.001);
  if (innerGlow) innerGlow.scale.set(0.001, 0.001, 0.001);

  // Waveform UI generation
  const waveform1 = document.getElementById('waveform1');
  if (waveform1) {
    for (let i = 0; i < 48; i++) {
      const bar = document.createElement('span');
      if (!reducedMotion) {
        bar.style.animationDelay = (i * 0.04) + 's';
        bar.style.animationDuration = (1 + Math.random() * 0.8) + 's';
      } else {
        bar.style.transform = `scaleY(${0.3 + Math.random() * 0.7})`;
      }
      waveform1.appendChild(bar);
    }
  }

  // Frequency Grid generation
  const freqGrid = document.getElementById('freqGrid');
  if (freqGrid) {
    for (let i = 0; i < 32; i++) {
      const cell = document.createElement('span');
      if (Math.random() > 0.5) cell.classList.add('active');
      freqGrid.appendChild(cell);
    }
    if (!reducedMotion) {
      freqInterval = setInterval(() => {
        const spans = freqGrid.querySelectorAll('span');
        if (spans) {
          spans.forEach(c => {
            c.classList.toggle('active', Math.random() > 0.5);
          });
        }
      }, 700);
    }
  }
} catch (error) {
  console.error('Initialization error during setup:', error);
  hidePreloader();
}

function generateArcCapsules() {
  try {
    const track = document.getElementById('capsuleTrack');
    if (!track) return;
    track.innerHTML = '';
    const totalCapsules = 48;
    const trackSize = track.offsetWidth || 800;
    const trackHalf = trackSize / 2;
    const arcStart = Math.PI * 0.85;
    const arcEnd = Math.PI * 0.15;
    const arcRadius = trackHalf * 0.48;
    const centerX = trackHalf;
    const centerY = trackHalf + trackHalf * 0.3;
    const colors = ['mint', 'pink', 'yellow', 'mint-pink', 'pink-yellow', 'mint', 'yellow', 'mint-pink'];

    for (let i = 0; i < totalCapsules; i++) {
      const t = i / (totalCapsules - 1);
      const angle = arcStart + t * (arcEnd - arcStart);
      const waveOffset = Math.sin(t * Math.PI * 4) * 12;
      const radius = arcRadius + waveOffset;
      const x = centerX + Math.cos(angle) * radius;
      const y = centerY - Math.sin(angle) * radius;
      const tangentAngle = angle - Math.PI / 2;
      const rotation = (tangentAngle * 180 / Math.PI) + (Math.sin(t * Math.PI * 6) * 15);
      const capsule = document.createElement('div');
      capsule.className = `capsule ${colors[i % colors.length]}`;
      capsule.style.left = `${x}px`;
      capsule.style.top = `${y}px`;
      capsule.style.transform = `translate(-50%, -50%) rotate(${rotation}deg)`;
      track.appendChild(capsule);
    }
  } catch (error) {
    console.error('Error generating arc capsules:', error);
  }
}

const backToTopBtn = document.getElementById('backToTop');
function handleBackToTopScroll() {
  if (backToTopBtn) {
    backToTopBtn.classList.toggle('visible', window.scrollY > 600);
  }
}
function handleBackToTopClick() {
  if (scrollTracker) {
    scrollTracker.scrollToTop();
  } else {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
}

function updateClocks() {
  const now = new Date();
  try {
    const berlinTime = new Intl.DateTimeFormat('en-GB', {
      timeZone: 'Europe/Berlin', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
    }).format(now);
    const tokyoTime = new Intl.DateTimeFormat('en-GB', {
      timeZone: 'Asia/Tokyo', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
    }).format(now);
    const berlinEl = document.getElementById('berlinClock');
    const tokyoEl = document.getElementById('tokyoClock');
    if (berlinEl) berlinEl.textContent = `${berlinTime} CET`;
    if (tokyoEl) tokyoEl.textContent = `${tokyoTime} JST`;
  } catch(e) {}
}

const progressBar = document.getElementById('progressBar');
const scrollIndicator = document.getElementById('scrollIndicator');
const statsBar = document.getElementById('statsBar');
const badgeEl = document.getElementById('badgeEl');
const sideLabel = document.querySelector('.side-label');
const transitionLabels = document.getElementById('transitionLabels');
const projectCards = document.querySelectorAll('.project-card');
const finalCtaArc = document.getElementById('finalCtaArc');

// Observer references for cleanup
let revealObserver = null;
let staggerObserver = null;
let groupObserver = null;
let projectObserver = null;
let ctaObserver = null;

try {
  generateArcCapsules();
  window.addEventListener('resize', generateArcCapsules);

  if (backToTopBtn) {
    window.addEventListener('scroll', handleBackToTopScroll);
    backToTopBtn.addEventListener('click', handleBackToTopClick);
  }

  updateClocks();
  clockInterval = setInterval(updateClocks, 1000);

  const revealElements = document.querySelectorAll('[data-reveal]');
  const staggerElements = document.querySelectorAll('[data-reveal-stagger]');
  const revealGroups = document.querySelectorAll('[data-reveal-group]');

  const observerOptions = {
    root: null, rootMargin: '0px 0px -10% 0px', threshold: 0.1
  };

  revealObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting && entry.target.dataset.revealed !== 'true') {
        entry.target.dataset.revealed = 'true';
        const delay = parseFloat(entry.target.dataset.delay || 0);
        gsap.killTweensOf(entry.target);
        gsap.to(entry.target, {
          opacity: 1, y: 0,
          duration: reducedMotion ? 0.01 : 1.2,
          delay: reducedMotion ? 0 : delay,
          ease: 'power3.out',
          onComplete: () => { entry.target.classList.add('revealed'); }
        });
      }
    });
  }, observerOptions);
  revealElements.forEach(el => revealObserver.observe(el));

  staggerObserver = new IntersectionObserver((entries) => {
    const intersectingEntries = entries.filter(e => e.isIntersecting);
    if (intersectingEntries.length > 0) {
      const parent = intersectingEntries[0].target.closest('.bento');
      if (parent && parent.dataset.staggerRevealed !== 'true') {
        parent.dataset.staggerRevealed = 'true';
        const cards = parent.querySelectorAll('[data-reveal-stagger]');
        gsap.killTweensOf(cards);
        gsap.to(cards, {
          opacity: 1, y: 0,
          duration: reducedMotion ? 0.01 : 1,
          stagger: reducedMotion ? 0 : 0.12,
          ease: 'power3.out'
        });
      }
    }
  }, observerOptions);
  staggerElements.forEach(el => staggerObserver.observe(el));

  groupObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting && entry.target.dataset.groupRevealed !== 'true') {
        entry.target.dataset.groupRevealed = 'true';
        const children = entry.target.querySelectorAll('[data-reveal-child]');
        children.forEach(child => {
          const delay = parseFloat(child.dataset.delay || 0);
          gsap.killTweensOf(child);
          gsap.to(child, {
            opacity: 1, y: 0,
            duration: reducedMotion ? 0.01 : 1.2,
            delay: reducedMotion ? 0 : delay,
            ease: 'power3.out',
            onComplete: () => { child.classList.add('revealed'); }
          });
        });
      }
    });
  }, { root: null, rootMargin: '0px 0px -15% 0px', threshold: 0.1 });
  revealGroups.forEach(group => groupObserver.observe(group));

  projectObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting && entry.target.dataset.cardRevealed !== 'true') {
        entry.target.dataset.cardRevealed = 'true';
        const idx = parseInt(entry.target.dataset.index || '0');
        const delay = idx * 0.15;
        gsap.killTweensOf(entry.target);
        gsap.fromTo(entry.target,
          { opacity: 0, y: 40, scale: 0.95 },
          {
            opacity: 1, y: 0, scale: 1,
            duration: reducedMotion ? 0.01 : 0.9,
            delay: reducedMotion ? 0 : delay,
            ease: 'power3.out',
            onComplete: () => { entry.target.classList.add('revealed'); }
          }
        );
      }
    });
  }, { threshold: 0.15, rootMargin: '0px 0px -5% 0px' });
  projectCards.forEach(card => {
    projectObserver.observe(card);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        card.click();
      }
    });
  });

  ctaObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting && entry.target.dataset.ctaRevealed !== 'true') {
        entry.target.dataset.ctaRevealed = 'true';
        gsap.killTweensOf(entry.target);
        gsap.to(entry.target, {
          opacity: 1, y: 0,
          duration: reducedMotion ? 0.01 : 1.2,
          ease: 'power3.out',
          onComplete: () => { entry.target.classList.add('revealed'); }
        });
      }
    });
  }, { threshold: 0.2 });
  if (finalCtaArc) ctaObserver.observe(finalCtaArc);
} catch (error) {
  console.error('Initialization error during setup observers/handlers:', error);
  hidePreloader();
}

const clock = new THREE.Clock();
let sceneReady = false;

const cursorDot = document.getElementById('cursorDot');
let cursorX = window.innerWidth / 2, cursorY = window.innerHeight / 2;
let cursorTargetX = cursorX, cursorTargetY = cursorY;
let cursorActive = false;

try {
  const hasFinePointer = window.matchMedia('(pointer: fine)').matches;
  if (hasFinePointer) {
    if (document.body) document.body.classList.add('cursor-active');
    cursorActive = true;
  }
} catch (e) {}

function handleCursorMouseMove(e) {
  cursorTargetX = e.clientX;
  cursorTargetY = e.clientY;
}
function handleTargetMouseMove(e) {
  targetMouseX = (e.clientX / window.innerWidth - 0.5) * 2;
  targetMouseY = (e.clientY / window.innerHeight - 0.5) * 2;
}

window.addEventListener('mousemove', handleCursorMouseMove);
window.addEventListener('mousemove', handleTargetMouseMove);

document.querySelectorAll('[data-card]').forEach(card => {
  card.addEventListener('mousemove', (e) => {
    const rect = card.getBoundingClientRect();
    card.style.setProperty('--mx', ((e.clientX - rect.left) / rect.width) * 100 + '%');
    card.style.setProperty('--my', ((e.clientY - rect.top) / rect.height) * 100 + '%');
  });
});

let isDisposed = false;
let animationFrameId = null;
const buttonListeners = [];

function animate() {
  if (isDisposed) return;
  try {
    animationFrameId = requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.1);
    const t = clock.getElapsedTime();

    if (scrollTracker) scrollTracker.update(dt, reducedMotion);
    const scrollProgressLocal = scrollTracker ? scrollTracker.getProgress() : 0;
    const { p1, p2, p3 } = scrollTracker ? scrollTracker.getPhases() : { p1: 0, p2: 0, p3: 0 };

    if (progressBar) progressBar.style.width = (scrollProgressLocal * 100) + '%';

    if (cursorActive && cursorDot) {
      cursorX += (cursorTargetX - cursorX) * 0.2;
      cursorY += (cursorTargetY - cursorY) * 0.2;
      cursorDot.style.transform = `translate(${cursorX}px, ${cursorY}px) translate(-50%, -50%)`;
    }

    mouseX += (targetMouseX - mouseX) * 0.04;
    mouseY += (targetMouseY - mouseY) * 0.04;

    if (sceneLifecycle) {
      sceneLifecycle.update(t, dt, p1, p2, p3, reducedMotion, mouseX, mouseY);
    }

    if (entityCoordinator) {
      entityCoordinator.update(t, p1, p2, p3, reducedMotion);
    }

    if (scrollIndicator) {
      scrollIndicator.classList.toggle('visible', scrollProgressLocal < 0.04);
    }

    const heroHidden = scrollProgressLocal > 0.1;
    if (statsBar) statsBar.style.opacity = heroHidden ? '0' : '1';
    if (badgeEl) badgeEl.style.opacity = heroHidden ? '0' : '1';
    if (sideLabel) sideLabel.style.opacity = heroHidden ? '0' : '0.7';

    const combinedMorph = (p1 + p2 + p3) / 3;
    const labelOpacity =
      combinedMorph > 0.15 && combinedMorph < 0.7
        ? Math.min(1, (combinedMorph - 0.15) * 3) * Math.min(1, (0.7 - combinedMorph) * 3)
        : 0;
    if (transitionLabels) transitionLabels.style.opacity = labelOpacity;

    if (!reducedMotion && Math.floor(t * 10) !== Math.floor((t - dt) * 10)) {
      if (window.statFreq && window.statRef) {
        window.statFreq.textContent = (432 + Math.sin(t * 0.3) * 0.8 + p2 * 10 + p3 * 4).toFixed(2) + ' Hz';
        window.statRef.textContent = (1.48 + Math.sin(t * 0.25) * 0.005 + p2 * 0.07 + p3 * 0.03).toFixed(3);
      }
    }

    if (sceneLifecycle) {
      sceneLifecycle.render();
    }
  } catch (error) {
    console.error('Error in animate loop:', error);
  }
}

function onSceneReady() {
  try {
    if (sceneReady) return;
    sceneReady = true;
    clearTimeout(preloaderFallbackTimeout);
    hidePreloader();

    if (reducedMotion) {
      if (sceneRoot) sceneRoot.scale.set(1, 1, 1);
      if (core) core.scale.set(1, 1, 1);
      if (innerGlow) innerGlow.scale.set(0.95, 0.95, 0.95);
      document.querySelectorAll('.eyebrow, .desc, .cta-row').forEach(el => {
        el.style.opacity = '1'; el.style.transform = 'translateY(0)';
      });
      document.querySelectorAll('h1 .word span').forEach(el => {
        el.style.transform = 'translateY(0)';
      });
      if (statsBar) statsBar.style.opacity = '1';
      if (badgeEl) badgeEl.style.opacity = '1';
      if (sideLabel) sideLabel.style.opacity = '0.7';
      if (projectCards) {
        projectCards.forEach(c => { c.dataset.cardRevealed = 'true'; c.classList.add('revealed'); });
      }
      if (finalCtaArc) { finalCtaArc.dataset.ctaRevealed = 'true'; finalCtaArc.classList.add('revealed'); }
      return;
    }

    const tl = gsap.timeline({ defaults: { ease: 'power3.out' } });
    if (sceneRoot) {
      tl.to(sceneRoot.scale, { x: 1, y: 1, z: 1, duration: 2.4, ease: 'expo.out' }, 0);
      tl.to(sceneRoot.rotation, { y: Math.PI * 1.5, duration: 2.8, ease: 'power2.out' }, 0);
    }
    if (core) tl.to(core.scale, { x: 1, y: 1, z: 1, duration: 2.2, ease: 'elastic.out(1, 0.55)' }, 0.15);
    if (innerGlow) tl.to(innerGlow.scale, { x: 0.95, y: 0.95, z: 0.95, duration: 2.2, ease: 'elastic.out(1, 0.55)' }, 0.2);
    
    tl.to('.eyebrow', { opacity: 1, y: 0, duration: 1 }, 0.5)
      .to('h1 .word span', { y: '0%', duration: 1.4, stagger: 0.15, ease: 'power4.out' }, 0.7)
      .to('.desc', { opacity: 1, y: 0, duration: 1.1 }, 1.3)
      .to('.cta-row', { opacity: 1, y: 0, duration: 1.1 }, 1.5)
      .to('.stats', { opacity: 1, duration: 1.2 }, 1.7)
      .to('.badge', { opacity: 1, duration: 1.2 }, 1.7)
      .to('.side-label', { opacity: 0.7, duration: 1.2 }, 1.7)
      .to('.scroll-indicator', { opacity: 1, duration: 1 }, 2.2);
  } catch (error) {
    console.error('Error in onSceneReady animation:', error);
    hidePreloader();
  }
}

try {
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      setTimeout(onSceneReady, 200);
    });
  });
} catch (e) {}

document.querySelectorAll('.btn').forEach(btn => {
  const onMouseEnter = () => {
    if (btn.classList.contains('btn-ghost') || btn.classList.contains('btn-light-outline')) return;
    gsap.to(btn, { scale: 1.05, duration: 0.4, ease: 'power2.out', overwrite: 'auto' });
  };
  const onMouseLeave = () => {
    if (btn.classList.contains('btn-ghost') || btn.classList.contains('btn-light-outline')) return;
    gsap.to(btn, { scale: 1, duration: 0.4, ease: 'power2.out', overwrite: 'auto' });
  };
  const onClick = () => {
    if (!sceneReady || reducedMotion) return;
    const animationTargets = [];
    if (sceneRoot) animationTargets.push(sceneRoot.rotation, sceneRoot.scale);
    if (core) animationTargets.push(core.scale);
    if (filmPass && filmPass.uniforms && filmPass.uniforms.chromaAmount) animationTargets.push(filmPass.uniforms.chromaAmount);
    if (bloomPass) animationTargets.push(bloomPass);

    gsap.killTweensOf(animationTargets);
    if (sceneRoot) {
      gsap.to(sceneRoot.rotation, { y: '+=' + Math.PI * 3, duration: 2.2, ease: 'power3.inOut' });
      gsap.to(sceneRoot.scale, { x: 1.2, y: 1.2, z: 1.2, duration: 0.6, yoyo: true, repeat: 1, ease: 'power2.out' });
    }
    if (core) {
      gsap.to(core.scale, { x: 1.6, y: 1.6, z: 1.6, duration: 0.5, yoyo: true, repeat: 1, ease: 'power2.out' });
    }
    if (filmPass && filmPass.uniforms && filmPass.uniforms.chromaAmount) {
      gsap.to(filmPass.uniforms.chromaAmount, { value: 0.004, duration: 0.4, yoyo: true, repeat: 1 });
    }
    if (bloomPass) {
      gsap.to(bloomPass, { strength: 1.1, duration: 0.5, yoyo: true, repeat: 1 });
    }
  };

  btn.addEventListener('mouseenter', onMouseEnter);
  btn.addEventListener('mouseleave', onMouseLeave);
  btn.addEventListener('click', onClick);
  buttonListeners.push({ btn, onMouseEnter, onMouseLeave, onClick });
});

window.statFreq = document.getElementById('stat-freq');
window.statRef = document.getElementById('stat-ref');

function dispose() {
  isDisposed = true;
  if (animationFrameId !== null) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }
  if (clock) clock.stop();
  gsap.killTweensOf('*');
  if (freqInterval) {
    clearInterval(freqInterval);
    freqInterval = null;
  }
  if (clockInterval) {
    clearInterval(clockInterval);
    clockInterval = null;
  }
  if (preloaderFallbackTimeout) {
    clearTimeout(preloaderFallbackTimeout);
  }

  // Clean up global error event listeners
  window.removeEventListener('error', handleGlobalError);
  window.removeEventListener('unhandledrejection', handleUnhandledRejection);

  // Clean up window / DOM event listeners
  if (reducedMotionQuery) {
    reducedMotionQuery.removeEventListener('change', handleReducedMotionChange);
  }
  window.removeEventListener('resize', generateArcCapsules);
  window.removeEventListener('scroll', handleBackToTopScroll);
  if (backToTopBtn) {
    backToTopBtn.removeEventListener('click', handleBackToTopClick);
  }
  window.removeEventListener('mousemove', handleCursorMouseMove);
  window.removeEventListener('mousemove', handleTargetMouseMove);

  // Clean up button event listeners
  buttonListeners.forEach(({ btn, onMouseEnter, onMouseLeave, onClick }) => {
    if (btn) {
      btn.removeEventListener('mouseenter', onMouseEnter);
      btn.removeEventListener('mouseleave', onMouseLeave);
      btn.removeEventListener('click', onClick);
    }
  });
  buttonListeners.length = 0;

  // Disconnect observers
  if (revealObserver) revealObserver.disconnect();
  if (staggerObserver) staggerObserver.disconnect();
  if (groupObserver) groupObserver.disconnect();
  if (projectObserver) projectObserver.disconnect();
  if (ctaObserver) ctaObserver.disconnect();

  if (entityCoordinator) entityCoordinator.dispose();
  if (sceneLifecycle) sceneLifecycle.dispose();
  if (scrollTracker) scrollTracker.dispose();
}

window.addEventListener('beforeunload', dispose);
window.addEventListener('pagehide', dispose);

try {
  if (scrollTracker) scrollTracker.updateScrollProgress();
  animate();
} catch (e) {
  console.error('Error starting animation loop:', e);
}
