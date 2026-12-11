import "./style.css";
import { sampleGraph } from "./data/sample";
import { SphericalGraph, type LabelMode, type SphereStyle } from "./graph/SphericalGraph";
import { buildGraphLookup } from "./graph/lookup";
import { groupNameFor } from "./obsidian/vaultGraph";
import type { GraphData, GraphNode } from "./types";


const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("App root is missing");

app.innerHTML = `
  <main class="app-shell">
    <div class="scene-settings" id="scene-settings">
      <button
        class="scene-settings__trigger"
        id="scene-settings-trigger"
        type="button"
        aria-label="Scene settings"
        aria-keyshortcuts="H"
        aria-controls="scene-settings-menu"
        aria-expanded="false"
        title="Scene settings"
      ><span aria-hidden="true"></span><span aria-hidden="true"></span><span aria-hidden="true"></span></button>
      <div class="scene-settings__menu" id="scene-settings-menu" role="dialog" aria-label="Scene settings" hidden>
        <div class="scene-settings__heading">
          <span>Scene settings</span>
          <small>Controls</small>
        </div>
        <div class="scene-settings__row scene-settings__row--labels">
          <span class="scene-settings__copy"><strong>Node labels</strong><small>All labels appear as you zoom in</small></span>
          <div class="label-mode-switch" role="group" aria-label="Node label mode">
            <button type="button" data-label-mode="none" aria-pressed="false">None</button>
            <button type="button" data-label-mode="important" aria-pressed="true" class="is-active">Key</button>
            <button type="button" data-label-mode="all" aria-pressed="false">All</button>
          </div>
        </div>
        <div class="scene-settings__row scene-settings__row--clusters">
          <span class="scene-settings__copy"><strong>Cluster depth</strong><small>Folder grouping depth</small></span>
          <div class="cluster-depth-switch" role="group" aria-label="Cluster folder depth">
            <button type="button" data-group-depth="1" aria-label="One folder level" aria-pressed="true" class="is-active">1</button>
            <button type="button" data-group-depth="2" aria-label="Two folder levels" aria-pressed="false">2</button>
            <button type="button" data-group-depth="3" aria-label="Three folder levels" aria-pressed="false">3</button>
          </div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="visual-brightness"><strong>Brightness</strong><small>CosmoGraph light intensity</small></label>
          <div class="brightness-control"><input id="visual-brightness" type="range" min="1" max="150" step="1" value="100" aria-label="CosmoGraph brightness"><output id="brightness-value" for="visual-brightness">100%</output></div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="rotation-speed"><strong>Rotation speed</strong><small>Planet and orbiting particles</small></label>
          <div class="brightness-control"><input id="rotation-speed" type="range" min="0" max="250" step="1" value="100"><output id="rotation-speed-value">100%</output></div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="breathing-speed"><strong>Breathing speed</strong><small>Rate of expansion and contraction</small></label>
          <div class="brightness-control"><input id="breathing-speed" type="range" min="25" max="250" step="1" value="100"><output id="breathing-speed-value">100%</output></div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="note-transition-speed"><strong>Note fade speed</strong><small>Expand and close animation</small></label>
          <div class="brightness-control"><input id="note-transition-speed" type="range" min="50" max="200" step="10" value="100" aria-label="Note fade speed"><output id="note-transition-value" for="note-transition-speed">100%</output></div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="node-glow"><strong>Node glow</strong><small>Notes and clusters</small></label>
          <div class="brightness-control"><input id="node-glow" type="range" min="0" max="200" step="1" value="100"><output id="node-glow-value">100%</output></div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="connection-glow"><strong>Connection glow</strong><small>Links between notes</small></label>
          <div class="brightness-control"><input id="connection-glow" type="range" min="0" max="200" step="1" value="100"><output id="connection-glow-value">100%</output></div>
        </div>
        <div class="scene-settings__row scene-settings__row--brightness">
          <label class="scene-settings__copy" for="bloom-strength"><strong>Bloom strength</strong><small>Overall glow and halo</small></label>
          <div class="brightness-control"><input id="bloom-strength" type="range" min="0" max="200" step="1" value="100"><output id="bloom-strength-value">100%</output></div>
        </div>
        <div class="scene-settings__actions">
          <button class="scene-menu-action" id="reset-brain-view" type="button">
            <span><strong>Reset brain view</strong><small>Scroll to fly · drag to orbit or look · Shift-drag to pan</small></span><span class="scene-menu-action__value">R</span>
          </button>
        </div>
        <div class="scene-settings__actions scene-settings__actions--motion">
          <button class="scene-menu-action" id="rotation-toggle" type="button" aria-pressed="true"><span><strong>Slow rotation</strong><small>Gently rotate the planet</small></span><span class="scene-menu-action__value">On</span></button>
          <button class="scene-menu-action" id="breathing-toggle" type="button" aria-pressed="true"><span><strong>Breathing animation</strong><small>Subtle, slow expansion and contraction</small></span><span class="scene-menu-action__value">On</span></button>
        </div>
        <div class="scene-settings__actions">
          <button class="scene-menu-action" id="cosmic-background-toggle" type="button" aria-pressed="false">
            <span><strong>Cosmic background</strong><small>Nebulae and distant galaxies</small></span>
            <span class="scene-menu-action__value">Enable</span>
          </button>
          <button class="scene-menu-action" id="immersive-toggle" type="button" aria-pressed="false">
            <span><strong>Scene</strong><small id="immersive-state">Hide interface (H)</small></span>
            <span class="scene-menu-action__value">Enable</span>
          </button>
        </div>
      </div>
    </div>

    <header class="topbar">
      <div class="brand" aria-label="CosmoGraph">
        <span class="brand-mark" aria-hidden="true"><span></span></span>
        <span class="brand-copy"><strong>CosmoGraph</strong><small>ваши мысли, связанные.</small></span>
      </div>
      <div class="top-actions">
        <label class="vault-button" for="vault-input">Открыть vault</label>
        <input id="vault-input" type="file" webkitdirectory multiple accept=".md,text/markdown" />
      </div>
    </header>

    <aside class="library-sidebar" aria-label="Vault sections">
      <nav id="group-list"></nav>
      <label class="search-field">
        <span class="sr-only">Search notes</span>
        <input id="search-input" type="search" placeholder="Search notes" autocomplete="off" />
        <span class="search-shortcut" aria-hidden="true">⌘K</span>
      </label>
    </aside>

    <section class="viewport" aria-label="3D note graph">
      <canvas id="graph-canvas" tabindex="0" aria-label="Brain graph. Scroll to fly toward the pointer, drag to orbit or look, Shift-drag to pan, W A S D to move, Q and E to change height, R to reset."></canvas>
      <div class="node-tooltip" id="node-tooltip" role="tooltip" hidden></div>
    </section>

    <aside class="note-panel" id="note-panel" aria-live="polite" hidden>
      <div class="panel-heading">
        <span class="panel-swatch" aria-hidden="true"></span>
        <p class="panel-group" id="panel-group"></p>
        <button class="panel-close" id="panel-close" type="button" aria-label="Close">Close</button>
      </div>
      <h1 id="panel-title"></h1>
      <p class="panel-path" id="panel-path"></p>
      <p class="panel-preview" id="panel-preview" hidden></p>
      <div class="focus-controls" id="focus-controls">
        <span class="focus-controls__copy"><strong>Neighborhood</strong><small id="focus-summary">Nearby note connections</small></span>
        <div class="focus-depth-switch" role="group" aria-label="Focus link depth">
          <button type="button" data-focus-depth="1" aria-label="Один шаг связей" aria-pressed="true" class="is-active">1</button>
          <button type="button" data-focus-depth="2" aria-label="Два шага связей" aria-pressed="false">2</button>
          <button type="button" data-focus-depth="3" aria-label="Три шага связей" aria-pressed="false">3</button>
        </div>
      </div>
      <dl class="panel-meta">
        <div><dt id="metric-label-a">Incoming links</dt><dd id="metric-value-a">0</dd></div>
        <div><dt id="metric-label-b">Outgoing links</dt><dd id="metric-value-b">0</dd></div>
      </dl>
      <div class="recent-block">
        <p>Related notes</p>
        <ul id="recent-notes"></ul>
      </div>
    </aside>

    <footer class="view-dock" aria-label="View mode">
      <div class="sphere-style-switch" role="group" aria-label="Sphere style">
        <button type="button" data-sphere-style="calm" aria-pressed="false">Calm</button>
        <button type="button" data-sphere-style="radiant" aria-pressed="true" class="is-active">Radiant</button>
      </div>
      <button type="button" id="focus-button" aria-pressed="false">Focus</button>
      <span id="dock-status">Loading ERIC vault</span>
    </footer>

    <div class="loading-state" id="loading-state" hidden>
      <div class="loading-orbit" aria-hidden="true"></div>
      <p>Building connection map</p>
    </div>
  </main>
`;

const canvas = document.querySelector<HTMLCanvasElement>("#graph-canvas")!;
const shell = document.querySelector<HTMLElement>(".app-shell")!;
const immersiveToggle = document.querySelector<HTMLButtonElement>("#immersive-toggle")!;
const immersiveState = document.querySelector<HTMLElement>("#immersive-state")!;
const cosmicBackgroundToggle = document.querySelector<HTMLButtonElement>("#cosmic-background-toggle")!;
const brightnessInput = document.querySelector<HTMLInputElement>("#visual-brightness")!;
const brightnessValue = document.querySelector<HTMLOutputElement>("#brightness-value")!;
const noteTransitionInput = document.querySelector<HTMLInputElement>("#note-transition-speed")!;
const noteTransitionValue = document.querySelector<HTMLOutputElement>("#note-transition-value")!;
const rotationToggle = document.querySelector<HTMLButtonElement>("#rotation-toggle")!;
const breathingToggle = document.querySelector<HTMLButtonElement>("#breathing-toggle")!;
const tuningSliders = [
  { input: document.querySelector<HTMLInputElement>("#rotation-speed")!, output: document.querySelector<HTMLOutputElement>("#rotation-speed-value")!, key: "eric.cosmograph.rotationSpeed", fallback: 100, apply: (v: number) => graph.setRotationSpeed(v / 100) },
  { input: document.querySelector<HTMLInputElement>("#breathing-speed")!, output: document.querySelector<HTMLOutputElement>("#breathing-speed-value")!, key: "eric.cosmograph.breathingSpeed", fallback: 100, apply: (v: number) => graph.setBreathingSpeed(v / 100) },
  { input: document.querySelector<HTMLInputElement>("#node-glow")!, output: document.querySelector<HTMLOutputElement>("#node-glow-value")!, key: "eric.cosmograph.nodeGlow", fallback: 100, apply: (v: number) => graph.setNodeGlow(v / 100) },
  { input: document.querySelector<HTMLInputElement>("#connection-glow")!, output: document.querySelector<HTMLOutputElement>("#connection-glow-value")!, key: "eric.cosmograph.connectionGlow", fallback: 100, apply: (v: number) => graph.setConnectionIntensity(v / 100) },
  { input: document.querySelector<HTMLInputElement>("#bloom-strength")!, output: document.querySelector<HTMLOutputElement>("#bloom-strength-value")!, key: "eric.cosmograph.bloomStrength", fallback: 100, apply: (v: number) => graph.setBloomIntensity(v / 100) },
];
const sceneSettings = document.querySelector<HTMLElement>("#scene-settings")!;
const sceneSettingsTrigger = document.querySelector<HTMLButtonElement>("#scene-settings-trigger")!;
const sceneSettingsMenu = document.querySelector<HTMLElement>("#scene-settings-menu")!;
const labelModeButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-label-mode]")];
const groupDepthButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-group-depth]")];
const fileInput = document.querySelector<HTMLInputElement>("#vault-input")!;
const searchInput = document.querySelector<HTMLInputElement>("#search-input")!;
const groupList = document.querySelector<HTMLElement>("#group-list")!;
const dockStatus = document.querySelector<HTMLElement>("#dock-status")!;
const notePanel = document.querySelector<HTMLElement>("#note-panel")!;
const panelTitle = document.querySelector<HTMLElement>("#panel-title")!;
const panelPath = document.querySelector<HTMLElement>("#panel-path")!;
const panelPreview = document.querySelector<HTMLElement>("#panel-preview")!;
const panelGroup = document.querySelector<HTMLElement>("#panel-group")!;
const metricLabelA = document.querySelector<HTMLElement>("#metric-label-a")!;
const metricLabelB = document.querySelector<HTMLElement>("#metric-label-b")!;
const metricValueA = document.querySelector<HTMLElement>("#metric-value-a")!;
const metricValueB = document.querySelector<HTMLElement>("#metric-value-b")!;
const recentNotes = document.querySelector<HTMLUListElement>("#recent-notes")!;
const panelClose = document.querySelector<HTMLButtonElement>("#panel-close")!;
const focusButton = document.querySelector<HTMLButtonElement>("#focus-button")!;
const focusSummary = document.querySelector<HTMLElement>("#focus-summary")!;
const focusDepthButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-focus-depth]")];
const tooltip = document.querySelector<HTMLElement>("#node-tooltip")!;
const loadingState = document.querySelector<HTMLElement>("#loading-state")!;
const sphereStyleButtons = [...document.querySelectorAll<HTMLButtonElement>("[data-sphere-style]")];

let sourceGraph = sampleGraph;
let currentLookup = buildGraphLookup(sampleGraph);
let currentGraphStatus = "Loading ERIC vault";
let noteSources = new Map<string, string>();
let notePanelOrigin: { x: number; y: number } | null = null;
let notePanelAnimation: Animation | null = null;
let currentNode: GraphNode | null = null;
let isImmersive = false;
let isFocusMode = false;
let currentFocusDepth = 1;
let currentGroupDepth = 1;
const graph = new SphericalGraph(canvas);
graph.setLocale("en");
window.addEventListener("message", (event) => {
  if (event.source !== window.parent || event.origin !== window.location.origin) return;
  const message = event.data as { type?: unknown; code?: unknown; pressed?: unknown };
  if (message.type === "eric-navigation-key" && typeof message.code === "string") {
    graph.setNavigationKey(message.code, message.pressed === true);
  }
});
const SPHERE_STYLE_KEY = "cosmograph-sphere-style";
const COSMIC_BACKGROUND_KEY = "cosmograph-cosmic-background";
const LABEL_MODE_KEY = "cosmograph-node-label-mode";
const GROUP_DEPTH_KEY = "cosmograph-cluster-folder-depth";
const BRIGHTNESS_KEY = "eric.cosmograph.brightness";
const NOTE_TRANSITION_SPEED_KEY = "eric.cosmograph.noteTransitionSpeed";
const ROTATION_KEY = "eric.cosmograph.rotation";
const BREATHING_KEY = "eric.cosmograph.breathing";
const LEGACY_LABELS_VISIBLE_KEY = "cosmograph-node-labels-visible";
let noteTransitionSpeed = 100;
try {
  const savedSpeed = Number(window.localStorage.getItem(NOTE_TRANSITION_SPEED_KEY));
  if (Number.isFinite(savedSpeed) && savedSpeed >= 50 && savedSpeed <= 200) noteTransitionSpeed = savedSpeed;
} catch { /* optional preference */ }

function fitSceneSettingsMenu() {
  let safeBottom = window.innerHeight - 12;
  try {
    const hostDocument = window.parent.document;
    const hostWorkspace = hostDocument.querySelector<HTMLElement>("#workspace");
    const activity = hostDocument.querySelector<HTMLElement>("#activity");
    if (activity && hostDocument.defaultView?.getComputedStyle(activity).display !== "none") {
      const bounds = activity.getBoundingClientRect();
      if (hostWorkspace?.dataset.dock === "right") {
        sceneSettings.style.right = `${Math.max(22, window.innerWidth - bounds.left + 12)}px`;
      } else {
        sceneSettings.style.removeProperty("right");
        safeBottom = Math.min(safeBottom, bounds.top - 8);
      }
    }
  } catch { /* standalone CosmoGraph has no host Pi panel */ }
  const menuTop = sceneSettingsMenu.getBoundingClientRect().top;
  sceneSettingsMenu.style.maxHeight = `${Math.max(120, safeBottom - menuTop)}px`;
}

function setSettingsOpen(open: boolean) {
  sceneSettingsMenu.hidden = !open;
  sceneSettingsTrigger.classList.toggle("is-active", open);
  sceneSettingsTrigger.setAttribute("aria-expanded", String(open));
  if (open) fitSceneSettingsMenu();
}

function fitNotePanel() {
  let safeBottom = window.innerHeight - 12;
  try {
    const hostDocument = window.parent.document;
    const hostWorkspace = hostDocument.querySelector<HTMLElement>("#workspace");
    const activity = hostDocument.querySelector<HTMLElement>("#activity");
    if (activity && hostWorkspace?.dataset.dock !== "right" && hostDocument.defaultView?.getComputedStyle(activity).display !== "none") {
      safeBottom = Math.min(safeBottom, activity.getBoundingClientRect().top - 8);
    }
  } catch { /* standalone CosmoGraph has no host Pi panel */ }
  const panelTop = notePanel.getBoundingClientRect().top;
  notePanel.style.maxHeight = `${Math.max(160, safeBottom - panelTop - 8)}px`;
}

window.addEventListener("resize", () => {
  if (!sceneSettingsMenu.hidden) fitSceneSettingsMenu();
  if (!notePanel.hidden) fitNotePanel();
});
try {
  const hostWorkspace = window.parent.document.querySelector<HTMLElement>("#workspace");
  if (hostWorkspace) new MutationObserver(() => {
    fitSceneSettingsMenu();
    if (!notePanel.hidden) fitNotePanel();
  }).observe(hostWorkspace, { attributes: true, attributeFilter: ["data-dock"] });
  fitSceneSettingsMenu();
} catch { /* standalone CosmoGraph has no host Pi panel */ }

function setLabelMode(mode: LabelMode, persist = true) {
  graph.setLabelMode(mode);
  labelModeButtons.forEach((button) => {
    const active = button.dataset.labelMode === mode;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  if (!persist) return;
  try {
    window.localStorage.setItem(LABEL_MODE_KEY, mode);
  } catch {
    // The visual preference remains active for the current session.
  }
}

function graphAtDepth(data: GraphData, depth: number): GraphData {
  return {
    ...data,
    nodes: data.nodes.map((node) => node.kind === "cluster" ? node : {
      ...node,
      group: groupNameFor(node.path, depth),
    }),
  };
}

function setGroupDepth(depth: number, persist = true, rebuild = true) {
  currentGroupDepth = Math.min(3, Math.max(1, Math.trunc(depth) || 1));
  groupDepthButtons.forEach((button) => {
    const active = Number(button.dataset.groupDepth) === currentGroupDepth;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  if (persist) {
    try {
      window.localStorage.setItem(GROUP_DEPTH_KEY, String(currentGroupDepth));
    } catch {
      // The visual preference remains active for the current session.
    }
  }
  if (rebuild) setGraphData(graphAtDepth(sourceGraph, currentGroupDepth), currentGraphStatus);
}

function setImmersive(next: boolean) {
  isImmersive = next;
  shell.classList.toggle("is-immersive", next);
  immersiveToggle.classList.toggle("is-active", next);
  immersiveToggle.setAttribute("aria-pressed", String(next));
  immersiveToggle.setAttribute("aria-label", next ? "Show interface" : "Hide interface");
  immersiveToggle.title = next ? "Show interface" : "Hide interface";
  immersiveState.textContent = next ? "Show interface" : "Hide interface (H)";
  immersiveToggle.querySelector<HTMLElement>(".scene-menu-action__value")!.textContent = next ? "Disable" : "Enable";
  if (next) {
    tooltip.hidden = true;
    setSettingsOpen(false);
  }
}

function setSphereStyle(style: SphereStyle) {
  graph.setSphereStyle(style);
  shell.dataset.sphereStyle = style;
  sphereStyleButtons.forEach((button) => {
    const active = button.dataset.sphereStyle === style;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  try {
    window.localStorage.setItem(SPHERE_STYLE_KEY, style);
  } catch {
    // The visual preference remains active for the current session.
  }
}

function setMotionToggle(button: HTMLButtonElement, enabled: boolean, label: string) {
  button.classList.toggle("is-active", enabled);
  button.setAttribute("aria-pressed", String(enabled));
  button.querySelector<HTMLElement>(".scene-menu-action__value")!.textContent = enabled ? "On" : "Off";
  button.setAttribute("aria-label", `${label}: ${enabled ? "on" : "off"}`);
}

function setBrightness(value: number, persist = true) {
  const brightness = Math.min(1.5, Math.max(0.01, value));
  brightnessInput.value = String(Math.round(brightness * 100));
  brightnessValue.value = `${Math.round(brightness * 100)}%`;
  graph.setBrightness(brightness);
  if (persist) { try { localStorage.setItem(BRIGHTNESS_KEY, String(brightness)); } catch { /* optional */ } }
}

function setNoteTransitionSpeed(value: number, persist = true) {
  noteTransitionSpeed = Math.min(200, Math.max(50, Math.round(value / 10) * 10));
  noteTransitionInput.value = String(noteTransitionSpeed);
  noteTransitionValue.value = `${noteTransitionSpeed}%`;
  if (persist) { try { localStorage.setItem(NOTE_TRANSITION_SPEED_KEY, String(noteTransitionSpeed)); } catch { /* optional */ } }
}

function noteTransitionDuration() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : Math.round(520 * 100 / noteTransitionSpeed);
}

function setRotation(enabled: boolean, persist = true) {
  graph.setAutoRotate(enabled);
  setMotionToggle(rotationToggle, enabled, "Slow rotation");
  if (persist) { try { localStorage.setItem(ROTATION_KEY, String(enabled)); } catch { /* optional */ } }
}

function setBreathing(enabled: boolean, persist = true) {
  graph.setBreathingEnabled(enabled);
  setMotionToggle(breathingToggle, enabled, "Breathing animation");
  if (persist) { try { localStorage.setItem(BREATHING_KEY, String(enabled)); } catch { /* optional */ } }
}

function setCosmicBackground(enabled: boolean, persist = true) {
  graph.setCosmicBackground(enabled);
  cosmicBackgroundToggle.classList.toggle("is-active", enabled);
  cosmicBackgroundToggle.setAttribute("aria-pressed", String(enabled));
  cosmicBackgroundToggle.querySelector<HTMLElement>(".scene-menu-action__value")!.textContent = enabled ? "Disable" : "Enable";
  if (!persist) return;
  try {
    window.localStorage.setItem(COSMIC_BACKGROUND_KEY, String(enabled));
  } catch {
    // The visual preference remains active for the current session.
  }
}

const readBoolean = (key: string, fallback: boolean) => {
  try { const value = localStorage.getItem(key); return value === null ? fallback : value === "true"; } catch { return fallback; }
};
let initialBrightness = 1;
try { const value = Number(localStorage.getItem(BRIGHTNESS_KEY)); if (Number.isFinite(value) && value >= 0.01 && value <= 1.5) initialBrightness = value; } catch { /* optional */ }
let initialSphereStyle: SphereStyle = "radiant";
try {
  const storedStyle = window.localStorage.getItem(SPHERE_STYLE_KEY);
  if (storedStyle === "calm" || storedStyle === "radiant") initialSphereStyle = storedStyle;
} catch {
  // Storage can be unavailable in privacy-restricted browser contexts.
}
setSphereStyle(initialSphereStyle);

let initialCosmicBackground = false;
try {
  initialCosmicBackground = window.localStorage.getItem(COSMIC_BACKGROUND_KEY) === "true";
} catch {
  // Storage can be unavailable in privacy-restricted browser contexts.
}
setCosmicBackground(initialCosmicBackground, false);
setBrightness(initialBrightness, false);
setNoteTransitionSpeed(noteTransitionSpeed, false);
setRotation(readBoolean(ROTATION_KEY, true), false);
setBreathing(readBoolean(BREATHING_KEY, true), false);
brightnessInput.addEventListener("input", () => setBrightness(Number(brightnessInput.value) / 100));
noteTransitionInput.addEventListener("input", () => setNoteTransitionSpeed(Number(noteTransitionInput.value)));
rotationToggle.addEventListener("click", () => setRotation(rotationToggle.getAttribute("aria-pressed") !== "true"));
breathingToggle.addEventListener("click", () => setBreathing(breathingToggle.getAttribute("aria-pressed") !== "true"));
for (const control of tuningSliders) {
  try {
    const saved = Number(localStorage.getItem(control.key));
    if (Number.isFinite(saved) && saved >= Number(control.input.min) && saved <= Number(control.input.max)) control.input.value = String(saved);
  } catch { /* optional preference storage */ }
  const apply = (persist: boolean) => {
    const value = Number(control.input.value);
    control.output.value = `${value}%`;
    control.apply(value);
    if (persist) { try { localStorage.setItem(control.key, String(value)); } catch { /* optional */ } }
  };
  control.input.addEventListener("input", () => apply(true));
  apply(false);
}

let initialLabelMode: LabelMode = "important";
try {
  const storedMode = window.localStorage.getItem(LABEL_MODE_KEY);
  if (storedMode === "none" || storedMode === "important" || storedMode === "all") {
    initialLabelMode = storedMode;
  } else if (window.localStorage.getItem(LEGACY_LABELS_VISIBLE_KEY) === "false") {
    initialLabelMode = "none";
  }
} catch {
  // Storage can be unavailable in privacy-restricted browser contexts.
}
setLabelMode(initialLabelMode, false);

let initialGroupDepth = 1;
try {
  const storedDepth = Number(window.localStorage.getItem(GROUP_DEPTH_KEY));
  if (storedDepth >= 1 && storedDepth <= 3) initialGroupDepth = storedDepth;
} catch {
  // Storage can be unavailable in privacy-restricted browser contexts.
}
setGroupDepth(initialGroupDepth, false, false);

function renderGroupList(data: GraphData) {
  const counts = new Map<string, number>();
  data.nodes.forEach((node) => counts.set(node.group, (counts.get(node.group) ?? 0) + 1));
  groupList.replaceChildren();

  const items: Array<[string, string, number]> = [["All notes", "", data.nodes.length]];
  [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6).forEach(([group, count]) => {
    items.push([group.replace(/^\d+[.]?\s*/, ""), group, count]);
  });

  items.forEach(([label, search, count], index) => {
    const button = document.createElement("button");
    button.type = "button";
    if (index === 0) button.classList.add("is-active");
    const name = document.createElement("span");
    name.textContent = label;
    const amount = document.createElement("small");
    amount.textContent = String(count);
    button.append(name, amount);
    button.addEventListener("click", () => {
      groupList.querySelectorAll("button").forEach((candidate) => candidate.classList.toggle("is-active", candidate === button));
      searchInput.value = search;
      graph.setSearch(search);
    });
    groupList.appendChild(button);
  });
}

function linkedNotes(node: GraphNode) {
  if (node.kind === "cluster") return (currentLookup.nodesByGroup.get(node.group) ?? []).slice(0, 3);
  return [...(currentLookup.adjacency.get(node.id) ?? [])]
    .map((id) => currentLookup.nodesById.get(id))
    .filter((candidate): candidate is GraphNode => Boolean(candidate))
    .slice(0, 3);
}

function updateFocusDepthButtons() {
  focusDepthButtons.forEach((button) => {
    const active = Number(button.dataset.focusDepth) === currentFocusDepth;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

function setFocusMode(active: boolean, node: GraphNode | null = currentNode) {
  if (!active || !node) {
    isFocusMode = false;
    graph.clearFocus();
    shell.classList.remove("is-focus-mode");
    focusButton.classList.remove("is-active");
    focusButton.setAttribute("aria-pressed", "false");
    focusButton.textContent = "Focus";
    focusSummary.textContent = "Nearby note connections";
    return;
  }

  isFocusMode = true;
  const noteCount = graph.setFocus(node.id, currentFocusDepth);
  shell.classList.add("is-focus-mode");
  focusButton.classList.add("is-active");
  focusButton.setAttribute("aria-pressed", "true");
  focusButton.textContent = "Exit focus";
  focusSummary.textContent = `${noteCount} note${noteCount === 1 ? "" : "s"} in focus`;
}

function setFocusDepth(depth: number) {
  currentFocusDepth = Math.min(3, Math.max(1, Math.trunc(depth) || 1));
  updateFocusDepthButtons();
  if (isFocusMode && currentNode) setFocusMode(true, currentNode);
}

function animateNotePanel(open: boolean, origin?: { x: number; y: number }) {
  notePanelAnimation?.cancel();
  if (origin) notePanelOrigin = origin;
  const rect = notePanel.getBoundingClientRect();
  const point = origin ?? notePanelOrigin ?? { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
  const originX = point.x - rect.left;
  const originY = point.y - rect.top;
  notePanel.style.transformOrigin = `${originX}px ${originY}px`;
  const animation = notePanel.animate(
    open
      ? [{ opacity: 0, transform: "scale(0.025)" }, { opacity: 1, transform: "scale(1)" }]
      : [{ opacity: 1, transform: "scale(1)" }, { opacity: 0, transform: "scale(0.025)" }],
    { duration: noteTransitionDuration(), easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "both" },
  );
  notePanelAnimation = animation;
  animation.onfinish = () => {
    if (notePanelAnimation !== animation) return;
    notePanelAnimation = null;
    animation.cancel();
    if (!open) {
      notePanel.hidden = true;
      notePanel.style.removeProperty("transform-origin");
      notePanelOrigin = null;
    }
  };
  animation.oncancel = () => { if (notePanelAnimation === animation) notePanelAnimation = null; };
}

function showNode(node: GraphNode | null, focus = true, origin?: { x: number; y: number }) {
  currentNode = node;
  if (!node) {
    if (isFocusMode) setFocusMode(false);
    if (!notePanel.hidden) animateNotePanel(false);
    return;
  }
  panelTitle.textContent = node.title;
  panelPath.textContent = node.path;
  panelGroup.textContent = node.kind === "cluster" ? "Cluster" : node.group.replace(/^\d+[.]?\s*/, "");
  const source = node.kind === "cluster" ? "" : noteSources.get(node.path) ?? "";
  const plain = source
    .replace(/^---\s*[\s\S]*?\n---\s*/u, "")
    .replace(/```[\s\S]*?```/gu, "")
    .replace(/!?\[([^\]]*)\]\([^)]*\)|\[\[([^\]|]*)(?:\|([^\]]*))?\]\]/gu, "$1$3$2")
    .replace(/^[#>*+-]+\s*/gmu, "")
    .replace(/[*_~`]/gu, "")
    .replace(/\s+/gu, " ")
    .trim();
  panelPreview.textContent = plain.length > 190 ? `${plain.slice(0, 187).trimEnd()}...` : plain;
  panelPreview.hidden = plain.length === 0;

  if (node.kind === "cluster") {
    metricLabelA.textContent = "Notes";
    metricValueA.textContent = String(node.noteCount ?? 0);
    metricLabelB.textContent = "Links";
    metricValueB.textContent = String(currentLookup.incidentEdgesByGroup.get(node.group) ?? 0);
  } else {
    metricLabelA.textContent = "Incoming links";
    metricValueA.textContent = String(currentLookup.incomingCounts.get(node.id) ?? 0);
    metricLabelB.textContent = "Outgoing links";
    metricValueB.textContent = String(currentLookup.outgoingCounts.get(node.id) ?? 0);
  }

  recentNotes.replaceChildren(...linkedNotes(node).map((linkedNode) => {
    const item = document.createElement("li");
    item.textContent = linkedNode.title;
    item.title = "Show on sphere";
    item.tabIndex = 0;
    item.addEventListener("click", (event) => showNode(linkedNode, true, { x: event.clientX, y: event.clientY }));
    item.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        const rect = item.getBoundingClientRect();
        showNode(linkedNode, true, { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 });
      }
    });
    return item;
  }));
  const panelWasHidden = notePanel.hidden;
  notePanel.hidden = false;
  fitNotePanel();
  if (origin) animateNotePanel(true, origin);
  else if (panelWasHidden) {
    const rect = notePanel.getBoundingClientRect();
    notePanelOrigin = { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
  }
  if (isFocusMode) setFocusMode(true, node);
  else if (focus) graph.focusNode(node.id);
}

function setGraphData(data: GraphData, status: string) {
  if (isFocusMode) setFocusMode(false);
  currentLookup = buildGraphLookup(data);
  graph.setData(data);
  renderGroupList(data);
  dockStatus.textContent = status;
  const selectedNode = currentNode ? data.nodes.find(node => node.id === currentNode?.id) ?? null : null;
  showNode(selectedNode, false);
}

function setSourceGraph(data: GraphData, status: string) {
  sourceGraph = data;
  currentGraphStatus = status;
  setGraphData(graphAtDepth(data, currentGroupDepth), status);
}

graph.setHandlers((node, x, y) => showNode(node, false, x === undefined || y === undefined ? undefined : { x, y }), (node, x, y) => {
  if (!node) {
    tooltip.hidden = true;
    return;
  }
  tooltip.textContent = node.title;
  tooltip.style.transform = `translate3d(${x + 14}px, ${y + 14}px, 0)`;
  tooltip.hidden = false;
});

async function loadEricVault() {
  loadingState.hidden = false;
  dockStatus.textContent = "Loading ERIC vault";
  try {
    const response = await fetch("/api/vault", { cache: "no-store" });
    if (!response.ok) throw new Error(`Vault endpoint returned ${response.status}`);
    const payload = await response.json() as { vaultName: string; documents: Array<{ path: string; source?: string; outgoing?: string[]; relationships?: { outgoing?: string[] } }> };
    noteSources = new Map(payload.documents.map(document => [document.path, document.source ?? ""]));
    const nodes = payload.documents.map((document) => {
      const path = document.path;
      const slash = path.lastIndexOf("/");
      const filename = slash >= 0 ? path.slice(slash + 1) : path;
      return { id: path, title: filename.replace(/\.md$/i, ""), path, group: groupNameFor(path, currentGroupDepth) };
    });
    const known = new Set(nodes.map((node) => node.id));
    const edges = payload.documents.flatMap((document) => (document.outgoing ?? document.relationships?.outgoing ?? [])
      .filter((target) => known.has(target))
      .map((target) => ({ source: document.path, target })));
    setSourceGraph({ nodes, edges }, payload.vaultName);
  } catch (error) {
    dockStatus.textContent = error instanceof Error ? error.message : "Could not load ERIC vault";
  } finally {
    loadingState.hidden = true;
  }
}

// ERIC supplies a read-only vault graph; the standalone folder picker is not used here.
fileInput.closest("label")?.remove();

searchInput.addEventListener("input", () => graph.setSearch(searchInput.value));
panelClose.addEventListener("click", () => showNode(null));
focusButton.addEventListener("click", () => {
  const target = currentNode ?? graph.getPrimaryNode();
  if (target) setFocusMode(!isFocusMode, target);
});
focusDepthButtons.forEach((button) => button.addEventListener("click", () => {
  setFocusDepth(Number(button.dataset.focusDepth));
  if (!isFocusMode && currentNode) setFocusMode(true, currentNode);
}));
sphereStyleButtons.forEach((button) => {
  button.addEventListener("click", () => setSphereStyle(button.dataset.sphereStyle as SphereStyle));
});
cosmicBackgroundToggle.addEventListener("click", () => {
  setCosmicBackground(cosmicBackgroundToggle.getAttribute("aria-pressed") !== "true");
});
immersiveToggle.addEventListener("click", () => setImmersive(!isImmersive));
sceneSettingsTrigger.addEventListener("click", () => setSettingsOpen(sceneSettingsMenu.hidden));
document.querySelector("#reset-brain-view")?.addEventListener("click", () => {
  graph.resetView();
  setSettingsOpen(false);
  canvas.focus({ preventScroll: true });
});
labelModeButtons.forEach((button) => button.addEventListener("click", () => {
  setLabelMode(button.dataset.labelMode as LabelMode);
}));
groupDepthButtons.forEach((button) => button.addEventListener("click", () => {
  setGroupDepth(Number(button.dataset.groupDepth));
}));
document.addEventListener("pointerdown", (event) => {
  if (!sceneSettingsMenu.hidden && event.target instanceof Node && !sceneSettings.contains(event.target)) {
    setSettingsOpen(false);
  }
});
document.addEventListener("keydown", (event) => {
  const editable = event.target instanceof Element && event.target.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"])');
  if (!editable && !event.repeat && !event.ctrlKey && !event.altKey && !event.metaKey && event.key.toLowerCase() === "h") {
    event.preventDefault();
    setImmersive(!isImmersive);
    return;
  }
  if (!event.repeat && !event.ctrlKey && !event.altKey && !event.metaKey && event.key === "F11") {
    event.preventDefault();
    (window.parent as Window & { __ericFullscreenWorkspace?: () => void }).__ericFullscreenWorkspace?.();
    return;
  }
  if (event.key !== "Escape") return;
  if (!sceneSettingsMenu.hidden) {
    setSettingsOpen(false);
    sceneSettingsTrigger.focus();
  } else if (!notePanel.hidden) {
    showNode(null);
  } else if (isFocusMode) {
    setFocusMode(false);
  } else if (isImmersive) {
    setImmersive(false);
  }
});

void loadEricVault();
updateFocusDepthButtons();

window.addEventListener("pagehide", () => graph.destroy(), { once: true });
