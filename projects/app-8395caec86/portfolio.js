/* @ts-self-types="./portfolio.d.ts" */
let __snippet0;
{
const snippetUrl = new URL("./snippets/cranpose-b0125bc958b5447d/inline0.js", import.meta.url).href;

let __cranposeFirstScreenGlsl = true;
let __cranposeFirstScreenPipelinesB64 = "";
let file;
function fetchFile(force = false) {
    if (!force && (!__cranposeFirstScreenGlsl || globalThis.__cranposeRecordFirstScreen)) return;
    file ??= fetch(new URL("../../first_screen_glsl.txt", snippetUrl))
        .then((response) => (response.ok ? response.arrayBuffer() : null))
        .catch(() => null)
        .then((buffer) => {
            if (!buffer) return null;
            const bytes = new Uint8Array(buffer);
            try {
                const screen = firstScreen(bytes);
                if (!probed && !taken) linkFirstScreen(screen);
                return bytes.subarray(0, screen.framework);
            } catch (error) { console.warn("[first-screen-glsl] " + error); }
            return bytes;
        });
}
let taken = false;
let linked = null;
function firstScreen(bytes) {
    const decoder = new TextDecoder();
    let at = 0;
    const field = () => {
        const start = bytes.indexOf(58, at) + 1;
        at = start + Number(decoder.decode(bytes.subarray(at, start - 1)));
        return bytes.subarray(start, at);
    };
    const text = () => decoder.decode(field());
    const number = () => Number(text());
    const skip = (fields) => { while (fields-- > 0) field(); };
    const stage = () => {
        const glsl = text();
        skip(4 * number());
        for (let textures = number(); textures > 0; textures--) {
            skip(4);
            skip(2 * number());
        }
        skip(2 * number() + 1);
        return glsl;
    };
    if (!text().startsWith("cranpose-first-screen-glsl/4/")) return { canvas: "", programs: [] };
    const canvas = text();
    const sizes = () => text().split(" ").filter(Boolean);
    const programs = [];
    for (let count = number(); count > 0; count--) {
        skip(1);
        programs.push({ sizes: sizes(), stages: [stage(), stage()] });
    }
    const framework = at;
    for (let count = number(); count > 0; count--) programs.push({ sizes: sizes(), stages: [text(), text()] });
    return { canvas, programs, framework };
}
function linkFirstScreen({ canvas: id, programs }) {
    const canvas = id && document.getElementById(id);
    // A canvas with a context draws on that one alone: a page whose own probe
    // refused WebGL2 goes on to draw pixels.
    if (!(canvas instanceof HTMLCanvasElement) || (globalThis.__cranposeGpuProbe?.webgl2 ?? "ok") !== "ok") return;
    const box = canvas.getBoundingClientRect();
    const width = Math.round(box.width * devicePixelRatio);
    const height = Math.round(box.height * devicePixelRatio);
    if (!width || !height) return;
    const distance = (size) => {
        const [drawnWidth, drawnHeight] = size.split("x");
        return Math.abs(Math.log(drawnWidth / box.width)) + Math.abs(Math.log(drawnHeight / box.height));
    };
    const nearest = Math.min(...programs.flatMap(({ sizes }) => sizes.map(distance)));
    const own = programs.filter(({ sizes }) => sizes.some((size) => distance(size) === nearest));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const gl = canvas.getContext("webgl2", { antialias: false, depth: false, stencil: false });
    if (!gl) return;
    linked = gl;
    canvas.addEventListener("webglcontextlost", firstScreenDrawn, { once: true });
    for (const name of ["KHR_parallel_shader_compile", "EXT_disjoint_timer_query_webgl2", "WEBGL_lose_context", "WEBGL_provoking_vertex"]) gl.getExtension(name);
    const adapter = gl.getExtension("WEBGL_debug_renderer_info");
    const read = [gl.VERSION, gl.SHADING_LANGUAGE_VERSION, adapter?.UNMASKED_VENDOR_WEBGL, adapter?.UNMASKED_RENDERER_WEBGL];
    const known = new Map(read.filter(Boolean).map((name) => [name, gl.getParameter(name)]));
    const getParameter = gl.getParameter.bind(gl);
    gl.getParameter = (name) => (known.has(name) ? known.get(name) : getParameter(name));
    gl.linkedPrograms = new Map();
    for (const { stages } of own) {
        const program = gl.createProgram();
        stages.forEach((glsl, index) => {
            const shader = gl.createShader(index === 0 ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER);
            gl.shaderSource(shader, glsl);
            gl.compileShader(shader);
            gl.attachShader(program, shader);
            gl.deleteShader(shader);
        });
        gl.linkProgram(program);
        // Chrome settles a link at the program's next use, 1-4 ms each on a
        // Mate 20 X, and a use from the page would wait for it.
        gl.validateProgram(program);
        gl.flush();
        gl.linkedPrograms.set(stages.join(""), program);
    }
}
function firstScreenLinks() {
    return linked !== null;
}
function firstScreenBuilt() {
    if (linked) delete linked.getParameter;
}
// The programs of the app's own shaders that a recording run links for its first
// picture, as lines of its stages.
const ownPrograms = new Set();
let drawn = false;
function firstScreenProgram(vertex, fragment) {
    if (!drawn) ownPrograms.add(["GLSL", vertex, fragment].join("\t").replaceAll("\n", "\v"));
}
function firstScreenPrograms(width, height, canvas) {
    const run = `${width}x${height}|${/[|\r\n]/.test(canvas) ? "" : canvas}|`;
    return Array.from(ownPrograms, (program) => run + program + "\n").join("");
}
function firstScreenDrawn() {
    drawn = true;
    firstScreenBuilt();
    linked?.linkedPrograms?.forEach((program) => linked.deleteProgram(program));
    if (linked) delete linked.linkedPrograms;
    linked = null;
}
function preloadedWebGpu() {
    const pre = globalThis.__cranposeGpuProbe;
    if (pre && typeof pre.webgpu === "string") return Promise.resolve(pre.webgpu);
    const pending = globalThis.__cranposeGpuProbePromise;
    if (pending && typeof pending.then === "function") {
        return pending.then((result) => {
            const status = typeof result?.webgpu === "string" ? result.webgpu : "null";
            if (result?.firstStart) writeCachedWebGpuVerdict(status);
            return status;
        });
    }
    return null;
}
const PROBE_CACHE_KEY = "cranpose_webgpu_probe_v1";
function currentUserAgent() {
    try { return typeof navigator !== "undefined" ? String(navigator.userAgent || "") : ""; }
    catch (_) { return ""; }
}
function readCachedWebGpuVerdict() {
    try {
        if (typeof localStorage === "undefined") return null;
        const ua = currentUserAgent();
        if (!ua) return null;
        const stored = localStorage.getItem(PROBE_CACHE_KEY);
        if (typeof stored !== "string") return null;
        const prefix = ua + "\n";
        if (!stored.startsWith(prefix)) return null;
        const verdict = stored.slice(prefix.length);
        return verdict === "ok" || verdict === "null" ? verdict : null;
    } catch (_) {
        return null;
    }
}
function writeCachedWebGpuVerdict(status) {
    try {
        if (typeof localStorage === "undefined") return;
        const ua = currentUserAgent();
        if (!ua) return;
        if (status === "ok" || status === "null") {
            localStorage.setItem(PROBE_CACHE_KEY, ua + "\n" + status);
        } else {
            localStorage.removeItem(PROBE_CACHE_KEY);
        }
    } catch (_) {}
}
function liveRequestAdapter() {
    return Promise.resolve()
        .then(() => navigator.gpu
            ? Promise.resolve(navigator.gpu.requestAdapter()).then((a) => (a ? "ok" : "null"))
            : "no-api")
        .catch((e) => "error:" + (e?.name && e?.message ? `${e.name}: ${e.message}` : e?.message || String(e)));
}
const backend = new URLSearchParams(location.search).get("backend");
let probe;
let probed = false;
let usedCachedNull = false;
let refreshedProbe = false;
function startProbe() {
    const pre = preloadedWebGpu();
    if (pre) {
        pre.then((status) => { if (status !== "ok") fetchFile(); });
        return pre;
    }
    if (backend !== "webgpu" && backend !== "cpu" && !globalThis.__cranposeRecordFirstScreen) {
        let hasGpuApi = false;
        try { hasGpuApi = !!navigator.gpu; } catch (_) {}
        if (hasGpuApi && readCachedWebGpuVerdict() === "null") {
            usedCachedNull = true;
            fetchFile();
            return Promise.resolve("null");
        }
    }
    const current = liveRequestAdapter();
    current.then((status) => {
        if (status === "ok" || status === "null") writeCachedWebGpuVerdict(status);
        if (status !== "ok") fetchFile();
    });
    return current;
}
function firstScreenWebGpu() {
    probed = true;
    if (probe) {
        const current = probe;
        probe = undefined;
        return current;
    }
    return startProbe();
}
function refreshWebGpuProbe() {
    if (!usedCachedNull || refreshedProbe) return;
    refreshedProbe = true;
    setTimeout(() => {
        liveRequestAdapter().then((status) => {
            writeCachedWebGpuVerdict(status);
        });
    }, 2500);
}
if (__cranposeFirstScreenGlsl && !globalThis.__cranposeRecordFirstScreen) {
    const preloaded = preloadedWebGpu();
    let hasGpuApi = false;
    try { hasGpuApi = !!navigator.gpu; } catch (_) {}
    if (preloaded) {
        probe = preloaded;
        if (backend === "gl") fetchFile();
        else if (backend !== "webgpu" && backend !== "cpu") {
            probe.then((status) => { if (status !== "ok") fetchFile(); });
        }
    } else if (backend === "gl" || (backend !== "webgpu" && backend !== "cpu" && !hasGpuApi)) {
        fetchFile();
    } else if (backend !== "webgpu" && backend !== "cpu") {
        if (readCachedWebGpuVerdict() === "null") {
            usedCachedNull = true;
            fetchFile();
            probe = Promise.resolve("null");
        } else {
            requestAnimationFrame(() => requestAnimationFrame(() => {
                if (!probed) probe ??= startProbe();
            }));
        }
    }
}
function firstScreenGlsl(force) {
    taken = true;
    if (force && !globalThis.__cranposeRecordFirstScreen) fetchFile(true);
    return file;
}
function firstScreenPipelines() {
    if (!__cranposeFirstScreenPipelinesB64) return new Uint8Array(0);
    const raw = atob(__cranposeFirstScreenPipelinesB64);
    const out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out;
}

__snippet0 = { firstScreenLinks, firstScreenBuilt, firstScreenProgram, firstScreenPrograms, firstScreenDrawn, firstScreenWebGpu, refreshWebGpuProbe, firstScreenGlsl, firstScreenPipelines };
}
const { firstScreenGlsl, firstScreenProgram, firstScreenPrograms } = __snippet0;
let __snippet1;
{
const snippetUrl = new URL("./snippets/cranpose-b0125bc958b5447d/inline4.js", import.meta.url).href;

const CSS = `[data-cranpose-startup-error]{position:fixed;inset:0;z-index:9999;display:grid;place-items:center;overflow:auto;box-sizing:border-box;padding:24px;background:#f6f7fb;color:#171821;font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}[data-cranpose-startup-error] .c{display:flex;flex-direction:column;align-items:center;width:min(28rem,100%);text-align:center}[data-cranpose-startup-error] .b{display:grid;place-items:center;width:3.5rem;height:3.5rem;margin-bottom:1.1rem;border:1px solid rgba(65,63,121,.1);border-radius:1.25rem;background:#fff;color:#bc3347;font-size:1.4rem;font-weight:750}[data-cranpose-startup-error] h1{margin:0 0 .7rem;font-size:1.1rem;font-weight:650;letter-spacing:-.01em}[data-cranpose-startup-error] p{margin:0 0 .65rem;max-width:100%;color:#4d5060;font-size:.88rem;line-height:1.5}[data-cranpose-startup-error] button{margin:.45rem 0 1rem;min-width:6.5rem;min-height:2.6rem;border:0;border-radius:.8rem;background:#27283a;color:#fff;font:inherit;font-size:.9rem;font-weight:600;cursor:pointer}[data-cranpose-startup-error] details{width:100%;text-align:left;color:#626577;font-size:.78rem}[data-cranpose-startup-error] summary{cursor:pointer;text-align:center;user-select:none}[data-cranpose-startup-error] pre{margin:.5rem 0 0;padding:.75rem;border-radius:.65rem;background:#eceef5;color:#2c2e3a;white-space:pre-wrap;overflow-wrap:anywhere;font-size:.75rem;line-height:1.45}`;
const CPU_CSS = `[data-cranpose-cpu-notice]{position:fixed;right:12px;bottom:12px;z-index:9998;max-width:min(24rem,calc(100vw - 24px));box-sizing:border-box;padding:8px 11px;border:1px solid rgba(39,40,58,.16);border-radius:10px;background:rgba(246,247,251,.95);color:#171821;box-shadow:0 4px 16px rgba(0,0,0,.14);font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:12px;line-height:1.45}[data-cranpose-cpu-notice] .row{display:flex;align-items:center;gap:8px}[data-cranpose-cpu-notice] .label{font-weight:600}[data-cranpose-cpu-notice] .dismiss{margin-left:auto;border:0;background:transparent;color:#4d5060;font:inherit;font-size:14px;line-height:1;padding:2px 4px;cursor:pointer;border-radius:4px}[data-cranpose-cpu-notice] .dismiss:hover{background:rgba(39,40,58,.08)}[data-cranpose-cpu-notice] details{margin-top:6px;color:#4d5060}[data-cranpose-cpu-notice] summary{cursor:pointer;user-select:none;font-weight:500}[data-cranpose-cpu-notice] p{margin:6px 0 0}[data-cranpose-cpu-notice] pre{margin:6px 0 0;padding:6px 8px;border-radius:6px;background:#eceef5;color:#2c2e3a;white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;line-height:1.4}`;
const BROWSER_HELP = [
    'In Chrome or Edge, open Settings \u2192 System, turn on \u201cUse graphics acceleration when available\u201d and relaunch (check chrome://gpu).',
    'In Firefox, open Settings \u2192 General \u2192 Performance, clear \u201cUse recommended performance settings\u201d, check \u201cUse hardware acceleration when available\u201d and restart Firefox. In Safari, choose Safari \u2192 Settings for this Website, clear \u201cEnable Lockdown Mode\u201d and reload.',
];
function asStatus(v) {
    if (typeof v === "string") return v;
    return "error:" + (v?.name && v?.message ? `${v.name}: ${v.message}` : v?.message || String(v));
}
function gpuReason(s) {
    if (s === "ok") return "available";
    if (s === "no-api") return "navigator.gpu is absent";
    if (s === "null") return "requestAdapter() returned no adapter";
    return s.startsWith("error:") ? s.slice(6) : s;
}
function glReason(s) {
    if (s === "ok") return "available";
    if (s === "null") return 'getContext("webgl2") returned null';
    if (s.startsWith("unavail:")) return s.slice(8);
    return s.startsWith("error:") ? s.slice(6) : s;
}
function gpuDetail(s, pref) {
    if (s === "ok") return pref === "gl" ? "WebGPU: available (skipped by ?backend=gl)" : "WebGPU: available";
    if (s === "no-api") return "WebGPU: unavailable (navigator.gpu is absent)";
    if (s === "null") return "WebGPU: unavailable (navigator.gpu.requestAdapter() returned null)";
    return `WebGPU: error (${s.startsWith("error:") ? s.slice(6) : s})`;
}
function glDetail(s, pref) {
    if (s === "ok") return pref === "webgpu" ? "WebGL2: available (skipped by ?backend=webgpu)" : "WebGL2: available";
    if (s === "null") return 'WebGL2: unavailable (canvas.getContext("webgl2") returned null)';
    if (s.startsWith("unavail:")) return `WebGL2: unavailable (${s.slice(8)})`;
    return `WebGL2: error (${s.startsWith("error:") ? s.slice(6) : s})`;
}
function ensureStyle(id, css) {
    if (!document.getElementById(id)) {
        const st = document.createElement("style");
        st.id = id;
        st.textContent = css;
        (document.head || document.body).appendChild(st);
    }
}
function makeEl(tag, text, cls) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
}
function showStartupError(canvas, pref, rawWebgpu, rawWebgl2) {
    const webgpu = asStatus(rawWebgpu);
    const webgl2 = asStatus(rawWebgl2);
    const technical = `backend preference: ${pref}\n${gpuDetail(webgpu, pref)}\n${glDetail(webgl2, pref)}`;
    let summary;
    let paragraphs;
    if (pref === "webgpu" && webgl2 === "ok") {
        const lead = `WebGPU is unavailable in this browser (${gpuReason(webgpu)}), though WebGL2 is available.`;
        const action = "Reload without ?backend=webgpu to let Cranpose start on WebGL2.";
        summary = `${lead} ${action}`;
        paragraphs = [lead, action];
    } else if (pref === "gl" && webgpu === "ok") {
        const lead = `WebGL2 is unavailable in this browser (${glReason(webgl2)}), though WebGPU is available.`;
        const action = "Reload without ?backend=gl to let Cranpose start on WebGPU.";
        summary = `${lead} ${action}`;
        paragraphs = [lead, action];
    } else if (pref === "auto" && webgl2 === "ok") {
        const lead = `WebGPU failed in this browser (${gpuReason(webgpu)}), though WebGL2 is available.`;
        const action = "Open this page with ?backend=gl to let Cranpose start on WebGL2.";
        summary = `${lead} ${action}`;
        paragraphs = [lead, action];
    } else {
        const lead = `This browser did not provide WebGPU (${gpuReason(webgpu)}) or WebGL2 (${glReason(webgl2)}).`;
        summary = lead;
        paragraphs = [lead, ...BROWSER_HELP];
    }
    console.error(`${summary}\n${technical}`);
    canvas.setAttribute("aria-hidden", "true");
    document.querySelector("[data-cranpose-startup-error]")?.remove();
    if (document.body) {
        ensureStyle("cranpose-startup-error-style", CSS);
        const main = makeEl("main");
        main.setAttribute("data-cranpose-startup-error", "true");
        main.setAttribute("role", "alert");
        const card = makeEl("div", null, "c");
        const badge = makeEl("div", "!", "b");
        badge.setAttribute("aria-hidden", "true");
        card.appendChild(badge);
        card.appendChild(makeEl("h1", "Cranpose couldn\u2019t start"));
        for (const text of paragraphs) card.appendChild(makeEl("p", text));
        const btn = makeEl("button", "Reload");
        btn.type = "button";
        btn.onclick = () => location.reload();
        card.appendChild(btn);
        const det = makeEl("details");
        det.appendChild(makeEl("summary", "Technical details"));
        det.appendChild(makeEl("pre", technical));
        card.appendChild(det);
        main.appendChild(card);
        document.body.appendChild(main);
    }
    const err = new Error(summary);
    err.cranposeStartupError = true;
    err.cranposeNoGpu = pref === "auto" || pref === "cpu";
    err.technicalDetails = technical;
    return err;
}
function showCpuNotice(canvas, requested, rawWebgpu, rawWebgl2) {
    document.querySelector("[data-cranpose-startup-error]")?.remove();
    document.querySelector("[data-cranpose-cpu-notice]")?.remove();
    canvas.removeAttribute("aria-hidden");
    if (!document.body) return;
    ensureStyle("cranpose-cpu-notice-style", CPU_CSS);
    const aside = makeEl("aside");
    aside.setAttribute("data-cranpose-cpu-notice", "true");
    aside.setAttribute("role", "status");
    aside.setAttribute("aria-live", "polite");
    const row = makeEl("div", null, "row");
    row.appendChild(makeEl(
        "span",
        requested ? "Drawing on CPU (?backend=cpu)" : "Drawing without a GPU",
        "label",
    ));
    const dismiss = makeEl("button", "\u00d7", "dismiss");
    dismiss.type = "button";
    dismiss.setAttribute("aria-label", "Dismiss notice");
    dismiss.onclick = () => aside.remove();
    row.appendChild(dismiss);
    aside.appendChild(row);
    if (!requested) {
        const webgpu = asStatus(rawWebgpu);
        const webgl2 = asStatus(rawWebgl2);
        const gpuFailure = typeof window !== "undefined" && typeof window.__cranposeGpuFailure === "string"
            ? window.__cranposeGpuFailure
            : "";
        const lead = gpuFailure && (webgpu === "ok" || webgl2 === "ok")
            ? `GPU startup failed (${gpuFailure}).`
            : `This browser did not provide WebGPU (${gpuReason(webgpu)}) or WebGL2 (${glReason(webgl2)}).`;
        const technical = `backend preference: auto\n${gpuDetail(webgpu, "auto")}\n${glDetail(webgl2, "auto")}${gpuFailure ? `\nGPU startup error: ${gpuFailure}` : ""}`;
        const det = makeEl("details");
        det.appendChild(makeEl("summary", "Details"));
        det.appendChild(makeEl("p", lead));
        for (const text of BROWSER_HELP) det.appendChild(makeEl("p", text));
        det.appendChild(makeEl("pre", technical));
        aside.appendChild(det);
    }
    document.body.appendChild(aside);
}

__snippet1 = { showStartupError, showCpuNotice };
}
const { showStartupError } = __snippet1;
let __snippet2;
{
const snippetUrl = new URL("./snippets/cranpose-b0125bc958b5447d/inline5.js", import.meta.url).href;

const DB_NAME = "cranpose-gpu-cache";
const STORE = "blobs";
const PRIOR_PRESENT_KEY = "cranpose_gpu_cache_v1";

function hasSavedCache(presentKey) {
    try {
        if (typeof localStorage !== "undefined") {
            return localStorage.getItem(presentKey) === "1";
        }
    } catch (_) {}
    return true;
}

function markCacheSaved(presentPrefix, presentKey) {
    try {
        if (typeof localStorage !== "undefined") {
            for (let i = localStorage.length - 1; i >= 0; i--) {
                const existing = localStorage.key(i);
                if (
                    existing === PRIOR_PRESENT_KEY
                    || (typeof existing === "string"
                        && existing.startsWith(presentPrefix)
                        && existing !== presentKey)
                ) {
                    localStorage.removeItem(existing);
                }
            }
            localStorage.setItem(presentKey, "1");
        }
    } catch (_) {}
}

function openDb() {
    return new Promise((resolve) => {
        try {
            if (typeof indexedDB === "undefined" || !indexedDB) {
                resolve(null);
                return;
            }
            const req = indexedDB.open(DB_NAME, 1);
            req.onupgradeneeded = () => {
                const db = req.result;
                if (!db.objectStoreNames.contains(STORE)) {
                    db.createObjectStore(STORE);
                }
            };
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => resolve(null);
            req.onblocked = () => resolve(null);
        } catch (_) {
            resolve(null);
        }
    });
}

function readKey(store, key) {
    return new Promise((resolve) => {
        try {
            const req = store.get(key);
            req.onsuccess = () => {
                const val = req.result;
                if (val instanceof Uint8Array) resolve(val);
                else if (val instanceof ArrayBuffer) resolve(new Uint8Array(val));
                else resolve(null);
            };
            req.onerror = () => resolve(null);
        } catch (_) {
            resolve(null);
        }
    });
}

function loadGpuCache(presentKey, firstScreenKey, visitedKey, keptPixelsKey) {
    const empty = [null, null, null];
    if (!hasSavedCache(presentKey)) {
        return Promise.resolve(empty);
    }
    const work = openDb().then((db) => {
        if (!db) return empty;
        return new Promise((resolve) => {
            try {
                const tx = db.transaction(STORE, "readonly");
                const store = tx.objectStore(STORE);
                Promise.all([
                    readKey(store, firstScreenKey),
                    readKey(store, visitedKey),
                    readKey(store, keptPixelsKey),
                ]).then((triple) => {
                    db.close();
                    resolve(triple);
                });
                tx.onerror = () => {
                    db.close();
                    resolve(empty);
                };
            } catch (_) {
                try { db.close(); } catch (_) {}
                resolve(empty);
            }
        });
    });
    // Ten short waits in place of a long one: a page that is busy as it starts
    // takes the answers of the database between them.
    const timeout = new Promise((resolve) => {
        let left = 10;
        const wait = () => left-- > 0 ? setTimeout(wait, 25) : resolve(empty);
        wait();
    });
    return Promise.race([work, timeout]);
}

function saveGpuCacheBlob(presentPrefix, presentKey, prefix, key, bytes) {
    openDb().then((db) => {
        if (!db) return;
        try {
            const tx = db.transaction(STORE, "readwrite");
            const store = tx.objectStore(STORE);
            store.put(new Uint8Array(bytes), key);
            const keysReq = store.getAllKeys();
            keysReq.onsuccess = () => {
                const keys = keysReq.result || [];
                for (let i = 0; i < keys.length; i++) {
                    const existing = keys[i];
                    if (typeof existing === "string" && existing.startsWith(prefix) && existing !== key) {
                        store.delete(existing);
                    }
                }
            };
            tx.oncomplete = () => {
                markCacheSaved(presentPrefix, presentKey);
                db.close();
            };
            tx.onerror = () => db.close();
            tx.onabort = () => db.close();
        } catch (_) {
            try { db.close(); } catch (_) {}
        }
    });
}

__snippet2 = { loadGpuCache, saveGpuCacheBlob };
}
const { loadGpuCache, saveGpuCacheBlob } = __snippet2;
let __snippet3;
{
const snippetUrl = new URL("./snippets/portfolio-203d886f7e14a27a/inline0.js", import.meta.url).href;

function has_mouse() {
  return matchMedia('(any-pointer: fine)').matches
}
// A mouse that comes later changes no size of the page.
const LAKE = has_mouse() ? 4000000 : 2450000
const name = 'devicePixelRatio'
const own = Object.getOwnPropertyDescriptor(window, name) ?? Object.getOwnPropertyDescriptor(Window.prototype, name)
let share = 1
const ratio = () => {
  const { innerWidth: w, innerHeight: h } = window
  const lake = w * h * (w >= 760 && w > h * 0.9 ? 0.47 : 0.68)
  const most = Math.sqrt(LAKE / Math.max(lake, 1))
  return Math.min(Math.max(Math.min(own.get.call(window), 2) * share, 0.75), most)
}
if (own?.get) Object.defineProperty(window, name, { configurable: true, get: ratio })
function sharpen(next) {
  if (next === share) return
  share = next
  // The app calls this inside a frame. It hears of the new size after it.
  setTimeout(() => window.dispatchEvent(new Event('resize')))
}

__snippet3 = { has_mouse, sharpen };
}
const import1 = __snippet3;
const import2 = __snippet3;
let __snippet4;
{
const snippetUrl = new URL("./snippets/cranpose-b0125bc958b5447d/inline3.js", import.meta.url).href;

let __cranposeFirstScreenWebGpu = {"build":"8a8c6234c7d0ba17","features":["timestamp-query"],"limits":["maxTextureDimension1D","maxTextureDimension2D"]};
const COMPILED_KEY = "cranpose_first_screen_webgpu";
const CREATES = ["createShaderModule", "createBindGroupLayout", "createPipelineLayout", "createRenderPipelineAsync"];
// What gives the browser's functions back, or null once the page answers no more.
let putBack = [];
let taken = false;
let answers = false;
let compiled = Promise.resolve();
function stored(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
}
function leftWebGpu() {
    const flag = "cranpose_webgpu_pipeline_fallback";
    try { if (sessionStorage.getItem(flag) === "1") return true; } catch (_) {}
    return history.state?.[flag] === "1";
}
async function startsOnWebGpu() {
    if (!__cranposeFirstScreenWebGpu || globalThis.__cranposeRecordFirstScreen || typeof document === "undefined" || !navigator.gpu) return false;
    if (["gl", "cpu"].includes(new URLSearchParams(location.search).get("backend")) || leftWebGpu()) return false;
    if ((globalThis.__cranposeGpuProbe?.webgpu ?? "ok") !== "ok" || stored(COMPILED_KEY) === __cranposeFirstScreenWebGpu.build) return false;
    const found = stored("cranpose_webgpu_probe_v1");
    if (found === `${navigator.userAgent}\nnull`) return false;
    if (!/Android/.test(navigator.userAgent) || found === `${navigator.userAgent}\nok`) return true;
    const system = await navigator.userAgentData?.getHighEntropyValues(["platformVersion"]);
    return parseInt(system?.platformVersion) >= 12;
}
function firstScreenOver() {
    answers = false;
    putBack?.forEach((put) => put());
    putBack = null;
}
function answer(object, name, reply) {
    const own = Object.getOwnPropertyDescriptor(object, name);
    putBack.push(() => (own ? Object.defineProperty(object, name, own) : delete object[name]));
    object[name] = reply;
}
function has({ features, limits }, { requiredFeatures = [], requiredLimits = {} }) {
    return Array.from(requiredFeatures).every((name) => features.has(name))
        && Object.entries(requiredLimits).every(([name, value]) => (name.startsWith("min") ? limits[name] <= value : limits[name] >= value));
}
function open() {
    const { features, limits } = __cranposeFirstScreenWebGpu;
    const { requestAdapter } = navigator.gpu;
    const ask = async (options) => requestAdapter.call(navigator.gpu, options);
    const options = { powerPreference: "high-performance" };
    let device = null;
    let lost = false;
    const opened = ask(options).then(async (adapter) => {
        if (!adapter || !putBack) return adapter;
        const made = await adapter.requestDevice({
            label: "Main Device",
            requiredFeatures: features.filter((name) => adapter.features.has(name)),
            requiredLimits: Object.fromEntries(limits.map((name) => [name, adapter.limits[name]])),
        });
        if (!putBack) {
            made.destroy();
            return ask(options);
        }
        device = made;
        device.lost.then(() => { lost = true; });
        putBack.push(() => { if (!taken) device.destroy(); });
        adapter.requestDevice = (asked) => {
            delete adapter.requestDevice;
            taken = true;
            if (!lost && has(device, asked)) return Promise.resolve(device);
            firstScreenOver();
            device.destroy();
            return ask(options).then((next) => next.requestDevice(asked));
        };
        return adapter;
    });
    const early = (asked) => opened.then((adapter) => (taken || lost ? ask(asked) : adapter), () => ask(asked));
    answer(navigator.gpu, "requestAdapter", early);
    return opened.then(() => device);
}
function makes(device, create, name, key) {
    const own = device[create];
    const made = new Map();
    answer(device, create, (asked) => {
        const early = made.get(key(asked));
        if (!early) return own.call(device, asked);
        return early instanceof Promise ? early.catch(() => own.call(device, asked)) : early;
    });
    return (asked) => {
        const written = key(asked);
        if (!made.has(written)) {
            made.set(written, own.call(device, asked));
            name?.(made.get(written), create + made.size);
        }
        return made.get(written);
    };
}
function nearest({ canvas: id, screens }) {
    const box = document.getElementById(id)?.getBoundingClientRect() ?? { width: innerWidth, height: innerHeight };
    const away = (drawn, side) => Math.abs(Math.log(drawn / Math.max(1, side)));
    const distance = ({ width, height, density }) => away(width, box.width) + away(height, box.height) + Math.abs(Math.log(density / devicePixelRatio));
    return screens.reduce((best, screen) => (distance(screen) < distance(best) ? screen : best));
}
function compile(device, file) {
    answers = true;
    const names = new WeakMap();
    const name = (made, text) => names.set(made, text);
    const written = (asked) => JSON.stringify(asked, (_, value) => names.get(value) ?? value);
    const [module, group, layout, pipeline] = [makes(device, CREATES[0], name, ({ code }) => code), makes(device, CREATES[1], name, written),
        makes(device, CREATES[2], name, written), makes(device, CREATES[3], null, written)];
    const stage = (asked) => ({ ...asked, module: module(file.modules[asked.module]) });
    const format = navigator.gpu.getPreferredCanvasFormat();
    compiled = Promise.allSettled(nearest(file).pipelines.map((index) => {
        const asked = file.pipelines[index];
        const of = file.layouts[asked.layout];
        const targets = asked.fragment.targets.map((target) => (target.format === "canvas" ? { ...target, format } : target));
        return pipeline({
            ...asked,
            layout: layout({ ...of, bindGroupLayouts: of.bindGroupLayouts.map((at) => group(file.groups[at])) }),
            vertex: stage(asked.vertex),
            fragment: { ...stage(asked.fragment), targets },
        });
    })).then(() => {});
}
startsOnWebGpu().then(async (starts) => {
    if (!starts || !putBack) return;
    const read = fetch(new URL("../../first_screen_webgpu.json", snippetUrl)).then((response) => response.json());
    const [file, device] = await Promise.all([read, open()]);
    if (device && putBack && !taken) compile(device, file);
}).catch((error) => console.warn("[first-screen-webgpu] " + error));
function firstScreenAnswers() {
    return answers && taken;
}
function firstScreenShown() {
    globalThis.__cranposeFirstScreenRecorder?.showed();
    firstScreenOver();
}
function firstScreenStarted() {
    if (!taken) firstScreenOver();
}
function firstScreenAsked() {
    answers = false;
    if (!__cranposeFirstScreenWebGpu) return;
    compiled.then(() => {
        try { localStorage.setItem(COMPILED_KEY, __cranposeFirstScreenWebGpu.build); } catch (_) {}
    });
}

__snippet4 = { firstScreenOver, firstScreenAnswers, firstScreenShown, firstScreenStarted, firstScreenAsked };
}
const import3 = __snippet4;
const import4 = __snippet0;
const import5 = __snippet0;
const import6 = __snippet4;
let __snippet5;
{
const snippetUrl = new URL("./snippets/cranpose-b0125bc958b5447d/inline2.js", import.meta.url).href;

const FALLBACK_KEY = "cranpose_webgpu_pipeline_fallback";
function storedInSession() {
    try { return sessionStorage.getItem(FALLBACK_KEY) === "1"; }
    catch (_) { return false; }
}
function webgpuPipelineFallbackFlag() {
    return storedInSession() || history.state?.[FALLBACK_KEY] === "1";
}
// Reloads the page with the flag set. A page without room in its session
// storage, or without the storage, keeps the flag in its history entry, which
// a reload opens again. A page that a reload brought back without the flag
// loses every flag. It reloads no more.
function reloadWithoutWebGpu() {
    try { sessionStorage.setItem(FALLBACK_KEY, "1"); } catch (_) {}
    if (!storedInSession()) {
        if (performance.getEntriesByType("navigation")[0]?.type === "reload") return false;
        try { history.replaceState({ ...history.state, [FALLBACK_KEY]: "1" }, ""); }
        catch (_) { return false; }
    }
    location.reload();
    return true;
}

__snippet5 = { webgpuPipelineFallbackFlag, reloadWithoutWebGpu };
}
const import7 = __snippet5;
let __snippet6;
{
const snippetUrl = new URL("./snippets/cranpose-b0125bc958b5447d/inline1.js", import.meta.url).href;

function preloadedWebGl2() {
    const pre = globalThis.__cranposeGpuProbe;
    return pre && typeof pre.webgl2 === "string" ? pre.webgl2 : undefined;
}
function probeWebGl2() {
    const pre = preloadedWebGl2();
    if (typeof pre === "string") {
        return pre;
    }
    try {
        const c = document.createElement("canvas");
        c.dataset.cranposeProbe = "1";
        let msg = "";
        const onErr = (e) => {
            const s = typeof e?.statusMessage === "string" ? e.statusMessage.trim() : "";
            if (s) msg = s;
        };
        c.addEventListener("webglcontextcreationerror", onErr);
        let ctx;
        try { ctx = c.getContext("webgl2"); }
        finally { c.removeEventListener("webglcontextcreationerror", onErr); }
        if (ctx) {
            try { ctx.getExtension("WEBGL_lose_context")?.loseContext?.(); } catch (_) {}
            return "ok";
        }
        return msg ? "unavail:" + msg : "null";
    } catch (e) {
        return "error:" + (e?.name && e?.message ? `${e.name}: ${e.message}` : e?.message || String(e));
    }
}

__snippet6 = { preloadedWebGl2, probeWebGl2 };
}
const import8 = __snippet6;
const import9 = __snippet0;
const import10 = __snippet0;
const import11 = __snippet0;
const import12 = __snippet6;
const import13 = __snippet5;
const import14 = __snippet4;
const import15 = __snippet4;
const import16 = __snippet4;


/**
 * @returns {Promise<void>}
 */
export function start() {
    const ret = wasm.start();
    return ret;
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Number_de2ab425d9b8b3e8: function(arg0) {
            const ret = Number(arg0);
            return ret;
        },
        __wbg_Window_0b840e95667dd838: function(arg0) {
            const ret = arg0.Window;
            return ret;
        },
        __wbg_WorkerGlobalScope_98c1d3158d7f939d: function(arg0) {
            const ret = arg0.WorkerGlobalScope;
            return ret;
        },
        __wbg___wbindgen_boolean_get_7ad5fa40acd34b97: function(arg0) {
            const v = arg0;
            const ret = typeof(v) === 'boolean' ? v : undefined;
            return isLikeNone(ret) ? 0xFFFFFF : ret ? 1 : 0;
        },
        __wbg___wbindgen_debug_string_dc1dadd35b3e7e2d: function(arg0, arg1) {
            const ret = debugString(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_falsy_f8663756777943e1: function(arg0) {
            const ret = !arg0;
            return ret;
        },
        __wbg___wbindgen_is_function_4c000aa02c8b9599: function(arg0) {
            const ret = typeof(arg0) === 'function';
            return ret;
        },
        __wbg___wbindgen_is_null_8442f39dfd49072b: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_string_025f5a7e962c86ed: function(arg0) {
            const ret = typeof(arg0) === 'string';
            return ret;
        },
        __wbg___wbindgen_is_undefined_d7900680c4b516fa: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_jsval_eq_a6eb8430514a3851: function(arg0, arg1) {
            const ret = arg0 === arg1;
            return ret;
        },
        __wbg___wbindgen_number_get_b43464d9a51bf96f: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'number' ? obj : undefined;
            getDataViewMemory0().setFloat64((arg0 >>> 0) + 8 * 1, isLikeNone(ret) ? 0 : ret, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, !isLikeNone(ret), true);
        },
        __wbg___wbindgen_string_get_79aced79d7fa0b56: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'string' ? obj : undefined;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_throw_a69a1cfc42edeaa0: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg__wbg_cb_unref_9baf4a35d4541521: function(arg0) {
            arg0._wbg_cb_unref();
        },
        __wbg_activeElement_0ddd708fa0093b25: function(arg0) {
            const ret = arg0.activeElement;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_activeTexture_3e12ac38c611238f: function(arg0, arg1) {
            arg0.activeTexture(arg1 >>> 0);
        },
        __wbg_activeTexture_5a374be44c2d9f31: function(arg0, arg1) {
            arg0.activeTexture(arg1 >>> 0);
        },
        __wbg_adapterInfo_7391b9c6a69878ff: function(arg0) {
            const ret = arg0.adapterInfo;
            return ret;
        },
        __wbg_addEventListener_a409fe8fd88372b4: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.addEventListener(getStringFromWasm0(arg1, arg2), arg3);
        }, arguments); },
        __wbg_allSettled_c4363520b6747d45: function(arg0) {
            const ret = Promise.allSettled(arg0);
            return ret;
        },
        __wbg_altKey_318b3d406d01c486: function(arg0) {
            const ret = arg0.altKey;
            return ret;
        },
        __wbg_altKey_961317c1887efe1e: function(arg0) {
            const ret = arg0.altKey;
            return ret;
        },
        __wbg_appendChild_ad0b6be786fa3d3c: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.appendChild(arg1);
            return ret;
        }, arguments); },
        __wbg_apply_f09069e68215f397: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.apply(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_architecture_5175992e11b4f8b4: function(arg0, arg1) {
            const ret = arg1.architecture;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_arrayBuffer_827072cd10e28aaf: function(arg0) {
            const ret = arg0.arrayBuffer();
            return ret;
        },
        __wbg_attachShader_1186799d96a9bb74: function(arg0, arg1, arg2) {
            arg0.attachShader(arg1, arg2);
        },
        __wbg_attachShader_d664ca32e5767d3b: function(arg0, arg1, arg2) {
            arg0.attachShader(arg1, arg2);
        },
        __wbg_beginQuery_8a395b848deae06f: function(arg0, arg1, arg2) {
            arg0.beginQuery(arg1 >>> 0, arg2);
        },
        __wbg_beginRenderPass_8c2a7fc1ef512738: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.beginRenderPass(arg1);
            return ret;
        }, arguments); },
        __wbg_bindAttribLocation_989577b52f19abe4: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.bindAttribLocation(arg1, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
        },
        __wbg_bindAttribLocation_d30826adbc8dc624: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.bindAttribLocation(arg1, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
        },
        __wbg_bindBufferRange_d5e22eff369bdf7e: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.bindBufferRange(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5);
        },
        __wbg_bindBuffer_90edd4b70b3a0962: function(arg0, arg1, arg2) {
            arg0.bindBuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindBuffer_b51c82e7fb625d05: function(arg0, arg1, arg2) {
            arg0.bindBuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindFramebuffer_3041681326e55d9b: function(arg0, arg1, arg2) {
            arg0.bindFramebuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindFramebuffer_a274a04c15ec88b2: function(arg0, arg1, arg2) {
            arg0.bindFramebuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindRenderbuffer_0ae30fecba48dc42: function(arg0, arg1, arg2) {
            arg0.bindRenderbuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindRenderbuffer_b193fa52b4f87e25: function(arg0, arg1, arg2) {
            arg0.bindRenderbuffer(arg1 >>> 0, arg2);
        },
        __wbg_bindSampler_3dec363495e5147d: function(arg0, arg1, arg2) {
            arg0.bindSampler(arg1 >>> 0, arg2);
        },
        __wbg_bindTexture_c7bcb67dd6757d30: function(arg0, arg1, arg2) {
            arg0.bindTexture(arg1 >>> 0, arg2);
        },
        __wbg_bindTexture_f25713fc2cf783db: function(arg0, arg1, arg2) {
            arg0.bindTexture(arg1 >>> 0, arg2);
        },
        __wbg_bindVertexArrayOES_f404307c057cff95: function(arg0, arg1) {
            arg0.bindVertexArrayOES(arg1);
        },
        __wbg_bindVertexArray_b2c1ec1266e95520: function(arg0, arg1) {
            arg0.bindVertexArray(arg1);
        },
        __wbg_bind_d56edc055bf60ce3: function(arg0, arg1) {
            const ret = arg0.bind(arg1);
            return ret;
        },
        __wbg_blendColor_1fd7a385830760fa: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendColor(arg1, arg2, arg3, arg4);
        },
        __wbg_blendColor_c21af7a78f95983e: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendColor(arg1, arg2, arg3, arg4);
        },
        __wbg_blendEquationSeparate_7543cb9818dd5266: function(arg0, arg1, arg2) {
            arg0.blendEquationSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blendEquationSeparate_c6919a30a6d9881f: function(arg0, arg1, arg2) {
            arg0.blendEquationSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blendEquation_8f47c5d3b14c90f1: function(arg0, arg1) {
            arg0.blendEquation(arg1 >>> 0);
        },
        __wbg_blendEquation_d362ee6a1fe17169: function(arg0, arg1) {
            arg0.blendEquation(arg1 >>> 0);
        },
        __wbg_blendFuncSeparate_1bc13c9068cfd59c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_blendFuncSeparate_da4cba8ac34a2e4d: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.blendFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_blendFunc_02144295b1fefda4: function(arg0, arg1, arg2) {
            arg0.blendFunc(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blendFunc_28c8e92fbdf0e4d6: function(arg0, arg1, arg2) {
            arg0.blendFunc(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_blitFramebuffer_b47ee13bb7baf658: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.blitFramebuffer(arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0);
        },
        __wbg_blur_97c0ec0bd1a9595f: function() { return handleError(function (arg0) {
            arg0.blur();
        }, arguments); },
        __wbg_body_954881276f2731ba: function(arg0) {
            const ret = arg0.body;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_bufferData_04df6a08a13c19b4: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferData_121b5996d610def9: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferData_41a1053db12c1d33: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferData_d3972c9f0cecdd7a: function(arg0, arg1, arg2, arg3) {
            arg0.bufferData(arg1 >>> 0, arg2, arg3 >>> 0);
        },
        __wbg_bufferSubData_0a0189af1c3877e2: function(arg0, arg1, arg2, arg3) {
            arg0.bufferSubData(arg1 >>> 0, arg2, arg3);
        },
        __wbg_bufferSubData_446120f4e60a853a: function(arg0, arg1, arg2, arg3) {
            arg0.bufferSubData(arg1 >>> 0, arg2, arg3);
        },
        __wbg_buttons_c683ad26fbc45c1e: function(arg0) {
            const ret = arg0.buttons;
            return ret;
        },
        __wbg_call_a3262fb19e5defc3: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.call(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_call_b2e2ed489b729391: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.call(arg1);
            return ret;
        }, arguments); },
        __wbg_charging_bb05b35f75711c93: function(arg0) {
            const ret = arg0.charging;
            return ret;
        },
        __wbg_clearBufferfv_33bcb9f88de0c12f: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.clearBufferfv(arg1 >>> 0, arg2, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_clearBufferiv_efd36b476f4170d9: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.clearBufferiv(arg1 >>> 0, arg2, getArrayI32FromWasm0(arg3, arg4));
        },
        __wbg_clearBufferuiv_1a50abce58c7f930: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.clearBufferuiv(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4));
        },
        __wbg_clearDepth_1b173349b5f1ac7b: function(arg0, arg1) {
            arg0.clearDepth(arg1);
        },
        __wbg_clearDepth_2fa1cfc90d898166: function(arg0, arg1) {
            arg0.clearDepth(arg1);
        },
        __wbg_clearStencil_3155de788b2fd066: function(arg0, arg1) {
            arg0.clearStencil(arg1);
        },
        __wbg_clearStencil_46a0d8c5a7730e62: function(arg0, arg1) {
            arg0.clearStencil(arg1);
        },
        __wbg_clear_70a7f7f6fee006c4: function(arg0, arg1) {
            arg0.clear(arg1 >>> 0);
        },
        __wbg_clear_f2750d092fda23e3: function(arg0, arg1) {
            arg0.clear(arg1 >>> 0);
        },
        __wbg_clientHeight_c63071c58c9ad0ca: function(arg0) {
            const ret = arg0.clientHeight;
            return ret;
        },
        __wbg_clientWaitSync_aec19a85584fadf7: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.clientWaitSync(arg1, arg2 >>> 0, arg3 >>> 0);
            return ret;
        },
        __wbg_clientWidth_0b6562f8045cb810: function(arg0) {
            const ret = arg0.clientWidth;
            return ret;
        },
        __wbg_clientX_a6e74fd1a6c6b8f3: function(arg0) {
            const ret = arg0.clientX;
            return ret;
        },
        __wbg_clientY_8a27eba3bc2fbdc5: function(arg0) {
            const ret = arg0.clientY;
            return ret;
        },
        __wbg_clipboardData_d8e553fee3449657: function(arg0) {
            const ret = arg0.clipboardData;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_clipboard_786e4af35cbfa58f: function(arg0) {
            const ret = arg0.clipboard;
            return ret;
        },
        __wbg_cloneNode_9921336c6c3e94ae: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.cloneNode(arg1 !== 0);
            return ret;
        }, arguments); },
        __wbg_closed_91bdf231c5a7c6bc: function() { return handleError(function (arg0) {
            const ret = arg0.closed;
            return ret;
        }, arguments); },
        __wbg_closest_99f74b376cf8bcbf: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.closest(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_code_552b0b6ee5b43c8d: function(arg0, arg1) {
            const ret = arg1.code;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_colorMask_7d36664c95dfd0d4: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.colorMask(arg1 !== 0, arg2 !== 0, arg3 !== 0, arg4 !== 0);
        },
        __wbg_colorMask_8ec83d62884dbc73: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.colorMask(arg1 !== 0, arg2 !== 0, arg3 !== 0, arg4 !== 0);
        },
        __wbg_compileShader_976dc442a67a9c4c: function(arg0, arg1) {
            arg0.compileShader(arg1);
        },
        __wbg_compileShader_b73d1bf649ec5e44: function(arg0, arg1) {
            arg0.compileShader(arg1);
        },
        __wbg_compressedTexSubImage2D_00c2e8e0e0aed47c: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.compressedTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8, arg9);
        },
        __wbg_compressedTexSubImage2D_594e1150a3fa0e78: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.compressedTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8);
        },
        __wbg_compressedTexSubImage2D_680e9b6072f2721a: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.compressedTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8);
        },
        __wbg_compressedTexSubImage3D_2c81a456151c2d34: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.compressedTexSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10, arg11);
        },
        __wbg_compressedTexSubImage3D_936f486ba534393d: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.compressedTexSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10);
        },
        __wbg_configure_aee8339201abe827: function() { return handleError(function (arg0, arg1) {
            arg0.configure(arg1);
        }, arguments); },
        __wbg_construct_0360cc6db1c3a75d: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.construct(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_contains_ec1ab873d73addb2: function(arg0, arg1) {
            const ret = arg0.contains(arg1);
            return ret;
        },
        __wbg_copyBufferSubData_10f3eafc08c464f7: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.copyBufferSubData(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5);
        },
        __wbg_copyBufferToBuffer_5931838b48616d84: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4, arg5);
        }, arguments); },
        __wbg_copyBufferToBuffer_66b4e1bec5f461ae: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4);
        }, arguments); },
        __wbg_copyTexSubImage2D_9f149fa1bae8b455: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.copyTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8);
        },
        __wbg_copyTexSubImage2D_c55e38bbade354fb: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8) {
            arg0.copyTexSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8);
        },
        __wbg_copyTexSubImage3D_1c12abc07cef2db9: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.copyTexSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9);
        },
        __wbg_copyTextureToBuffer_7130e04f3eb5eb4e: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.copyTextureToBuffer(arg1, arg2, arg3);
        }, arguments); },
        __wbg_copyTextureToTexture_3e11b35ec3f554d9: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.copyTextureToTexture(arg1, arg2, arg3);
        }, arguments); },
        __wbg_createBindGroupLayout_4a7a758725f25874: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBindGroupLayout(arg1);
            return ret;
        }, arguments); },
        __wbg_createBindGroup_dbd93a5b88b6fbe6: function(arg0, arg1) {
            const ret = arg0.createBindGroup(arg1);
            return ret;
        },
        __wbg_createBuffer_70bad89f58b03535: function(arg0) {
            const ret = arg0.createBuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createBuffer_b0577d5a4244f8eb: function(arg0) {
            const ret = arg0.createBuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createBuffer_b5bcee62615f38eb: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBuffer(arg1);
            return ret;
        }, arguments); },
        __wbg_createCommandEncoder_f74de53318707f38: function(arg0, arg1) {
            const ret = arg0.createCommandEncoder(arg1);
            return ret;
        },
        __wbg_createElement_8706dc39bcfdd837: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.createElement(getStringFromWasm0(arg1, arg2));
            return ret;
        }, arguments); },
        __wbg_createFramebuffer_14fda6a4927dde7d: function(arg0) {
            const ret = arg0.createFramebuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createFramebuffer_1cdfccfbb2105ceb: function(arg0) {
            const ret = arg0.createFramebuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createPipelineLayout_eb0072a53b0819a0: function(arg0, arg1) {
            const ret = arg0.createPipelineLayout(arg1);
            return ret;
        },
        __wbg_createProgram_1672d0e11116257d: function(arg0) {
            const ret = arg0.createProgram();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createProgram_88135b6e969c1b6d: function(arg0) {
            const ret = arg0.createProgram();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createQuery_5f9a85e5b7fd6d1a: function(arg0) {
            const ret = arg0.createQuery();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createRenderPipelineAsync_81a7b16fc7430e84: function(arg0, arg1) {
            const ret = arg0.createRenderPipelineAsync(arg1);
            return ret;
        },
        __wbg_createRenderPipeline_8cf5406ada630f0a: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createRenderPipeline(arg1);
            return ret;
        }, arguments); },
        __wbg_createRenderbuffer_04e3fbffb3c7d111: function(arg0) {
            const ret = arg0.createRenderbuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createRenderbuffer_676b4f56f3ee9dcc: function(arg0) {
            const ret = arg0.createRenderbuffer();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createSampler_5e7b204f9e25655f: function(arg0, arg1) {
            const ret = arg0.createSampler(arg1);
            return ret;
        },
        __wbg_createSampler_871e9652b4034ddc: function(arg0) {
            const ret = arg0.createSampler();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createShaderModule_508bc3822a9efa6a: function(arg0, arg1) {
            const ret = arg0.createShaderModule(arg1);
            return ret;
        },
        __wbg_createShader_8b956746c223fbb1: function(arg0, arg1) {
            const ret = arg0.createShader(arg1 >>> 0);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createShader_ccb0c4c8352e4f9d: function(arg0, arg1) {
            const ret = arg0.createShader(arg1 >>> 0);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createTexture_89f07ff9f5c58541: function(arg0) {
            const ret = arg0.createTexture();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createTexture_a82012211e6722a2: function(arg0) {
            const ret = arg0.createTexture();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createTexture_b0f96dfbf88bc0e8: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createTexture(arg1);
            return ret;
        }, arguments); },
        __wbg_createVertexArrayOES_8ddc4cbfc7a0c595: function(arg0) {
            const ret = arg0.createVertexArrayOES();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createVertexArray_36b17e449336b46c: function(arg0) {
            const ret = arg0.createVertexArray();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_createView_13694e82e84f6c71: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createView(arg1);
            return ret;
        }, arguments); },
        __wbg_ctrlKey_668757c8822d0b8f: function(arg0) {
            const ret = arg0.ctrlKey;
            return ret;
        },
        __wbg_ctrlKey_6a457f83c7d6a5ed: function(arg0) {
            const ret = arg0.ctrlKey;
            return ret;
        },
        __wbg_cullFace_831da7267b729185: function(arg0, arg1) {
            arg0.cullFace(arg1 >>> 0);
        },
        __wbg_cullFace_b68e4df62b5753d9: function(arg0, arg1) {
            arg0.cullFace(arg1 >>> 0);
        },
        __wbg_dataTransfer_d66a6cb750cf5021: function(arg0) {
            const ret = arg0.dataTransfer;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_data_961519afdbd705bc: function(arg0, arg1) {
            const ret = arg1.data;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_defaultView_7bb270ce2870aa81: function(arg0) {
            const ret = arg0.defaultView;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_deleteBuffer_12ceebebfb8262fd: function(arg0, arg1) {
            arg0.deleteBuffer(arg1);
        },
        __wbg_deleteBuffer_b2f5f688ca6758d6: function(arg0, arg1) {
            arg0.deleteBuffer(arg1);
        },
        __wbg_deleteFramebuffer_3ddf681182ff52d0: function(arg0, arg1) {
            arg0.deleteFramebuffer(arg1);
        },
        __wbg_deleteFramebuffer_5c2a46e60bfdcd25: function(arg0, arg1) {
            arg0.deleteFramebuffer(arg1);
        },
        __wbg_deleteProgram_db72e8a20c2d94e1: function(arg0, arg1) {
            arg0.deleteProgram(arg1);
        },
        __wbg_deleteProgram_e895a0f39208c804: function(arg0, arg1) {
            arg0.deleteProgram(arg1);
        },
        __wbg_deleteProperty_8638901ff2134d57: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.deleteProperty(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_deleteQuery_d35181106f6d43a6: function(arg0, arg1) {
            arg0.deleteQuery(arg1);
        },
        __wbg_deleteRenderbuffer_24b6af26ff968995: function(arg0, arg1) {
            arg0.deleteRenderbuffer(arg1);
        },
        __wbg_deleteRenderbuffer_dbe8e2e5fa374c34: function(arg0, arg1) {
            arg0.deleteRenderbuffer(arg1);
        },
        __wbg_deleteSampler_8a65679030b76b1d: function(arg0, arg1) {
            arg0.deleteSampler(arg1);
        },
        __wbg_deleteShader_742c6f2ab774714e: function(arg0, arg1) {
            arg0.deleteShader(arg1);
        },
        __wbg_deleteShader_a8b735fcbbe0924b: function(arg0, arg1) {
            arg0.deleteShader(arg1);
        },
        __wbg_deleteSync_5f6c0e7645164306: function(arg0, arg1) {
            arg0.deleteSync(arg1);
        },
        __wbg_deleteTexture_79bce92e2466840b: function(arg0, arg1) {
            arg0.deleteTexture(arg1);
        },
        __wbg_deleteTexture_d9c2b4d058146df4: function(arg0, arg1) {
            arg0.deleteTexture(arg1);
        },
        __wbg_deleteVertexArrayOES_1f5f82ae917d1160: function(arg0, arg1) {
            arg0.deleteVertexArrayOES(arg1);
        },
        __wbg_deleteVertexArray_497a349af6f0364e: function(arg0, arg1) {
            arg0.deleteVertexArray(arg1);
        },
        __wbg_delete_308f6b8c4ca0210c: function(arg0, arg1) {
            const ret = arg0.delete(arg1);
            return ret;
        },
        __wbg_deltaMode_6803123301f6f1f8: function(arg0) {
            const ret = arg0.deltaMode;
            return ret;
        },
        __wbg_deltaX_ba19687f59886277: function(arg0) {
            const ret = arg0.deltaX;
            return ret;
        },
        __wbg_deltaY_413464fac694c5b7: function(arg0) {
            const ret = arg0.deltaY;
            return ret;
        },
        __wbg_depthFunc_06117cbf1247b493: function(arg0, arg1) {
            arg0.depthFunc(arg1 >>> 0);
        },
        __wbg_depthFunc_ec60a944eb0175ac: function(arg0, arg1) {
            arg0.depthFunc(arg1 >>> 0);
        },
        __wbg_depthMask_2642483e3ca42af3: function(arg0, arg1) {
            arg0.depthMask(arg1 !== 0);
        },
        __wbg_depthMask_5abd7cab95855689: function(arg0, arg1) {
            arg0.depthMask(arg1 !== 0);
        },
        __wbg_depthRange_e0212f3d84c3a97d: function(arg0, arg1, arg2) {
            arg0.depthRange(arg1, arg2);
        },
        __wbg_depthRange_e3660203c61762c1: function(arg0, arg1, arg2) {
            arg0.depthRange(arg1, arg2);
        },
        __wbg_description_7d55029f254965f1: function(arg0, arg1) {
            const ret = arg1.description;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_destroy_2a38425cfb2c4959: function(arg0) {
            arg0.destroy();
        },
        __wbg_destroy_2aa96384bc6b9be9: function(arg0) {
            arg0.destroy();
        },
        __wbg_destroy_ebb1ddc10a69edb4: function(arg0) {
            arg0.destroy();
        },
        __wbg_devicePixelRatio_96d662ff77b2c4ba: function(arg0) {
            const ret = arg0.devicePixelRatio;
            return ret;
        },
        __wbg_disableVertexAttribArray_8deeac53c2155bf1: function(arg0, arg1) {
            arg0.disableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_disableVertexAttribArray_df2206a546ee44dd: function(arg0, arg1) {
            arg0.disableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_disable_8200293acb2acef2: function(arg0, arg1) {
            arg0.disable(arg1 >>> 0);
        },
        __wbg_disable_cb3792586052c86d: function(arg0, arg1) {
            arg0.disable(arg1 >>> 0);
        },
        __wbg_documentElement_f974a4fe1787d9eb: function(arg0) {
            const ret = arg0.documentElement;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_document_57ebcbd4f26217d1: function(arg0) {
            const ret = arg0.document;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_drawArraysInstancedANGLE_ea713c1fccdbef9c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.drawArraysInstancedANGLE(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_drawArraysInstanced_2eb432f6670e06cf: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.drawArraysInstanced(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_drawArrays_6ac8aafd654abd56: function(arg0, arg1, arg2, arg3) {
            arg0.drawArrays(arg1 >>> 0, arg2, arg3);
        },
        __wbg_drawArrays_a84b9461c60b5d98: function(arg0, arg1, arg2, arg3) {
            arg0.drawArrays(arg1 >>> 0, arg2, arg3);
        },
        __wbg_drawBuffersWEBGL_f5ba1e5b33e13434: function(arg0, arg1) {
            arg0.drawBuffersWEBGL(arg1);
        },
        __wbg_drawBuffers_e9ed57c3e39025d2: function(arg0, arg1) {
            arg0.drawBuffers(arg1);
        },
        __wbg_drawElementsInstancedANGLE_a1590bf3203e1794: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.drawElementsInstancedANGLE(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_drawElementsInstanced_012ff48ca030bce1: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.drawElementsInstanced(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_drawIndexed_1a14f1809e31d039: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.drawIndexed(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5 >>> 0);
        },
        __wbg_draw_17c34e3d7c5ca289: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.draw(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_enableVertexAttribArray_1f336bac1ea51271: function(arg0, arg1) {
            arg0.enableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_enableVertexAttribArray_e34bae2097ed397a: function(arg0, arg1) {
            arg0.enableVertexAttribArray(arg1 >>> 0);
        },
        __wbg_enable_b27e2aaba713da98: function(arg0, arg1) {
            arg0.enable(arg1 >>> 0);
        },
        __wbg_enable_e1aec59ca459898a: function(arg0, arg1) {
            arg0.enable(arg1 >>> 0);
        },
        __wbg_endQuery_d29b311742ec94f0: function(arg0, arg1) {
            arg0.endQuery(arg1 >>> 0);
        },
        __wbg_end_7aa4c1b1a2173182: function(arg0) {
            arg0.end();
        },
        __wbg_error_757e9472f8410341: function(arg0, arg1) {
            let deferred0_0;
            let deferred0_1;
            try {
                deferred0_0 = arg0;
                deferred0_1 = arg1;
                console.error(getStringFromWasm0(arg0, arg1));
            } finally {
                wasm.__wbindgen_free(deferred0_0, deferred0_1, 1);
            }
        },
        __wbg_error_e74ae6c1c10a05a2: function(arg0) {
            const ret = arg0.error;
            return ret;
        },
        __wbg_exitFullscreen_c57ee9faa9ce93ef: function(arg0) {
            arg0.exitFullscreen();
        },
        __wbg_features_36ffd6e3ae222d7b: function(arg0) {
            const ret = arg0.features;
            return ret;
        },
        __wbg_fenceSync_4058c9ed2811c5ae: function(arg0, arg1, arg2) {
            const ret = arg0.fenceSync(arg1 >>> 0, arg2 >>> 0);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_files_63ccbb87069dae27: function(arg0) {
            const ret = arg0.files;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_finish_508c2c4980018927: function(arg0) {
            arg0.finish();
        },
        __wbg_finish_8e1bf55b610aa27f: function(arg0, arg1) {
            const ret = arg0.finish(arg1);
            return ret;
        },
        __wbg_finish_a2b803926ad2bdfb: function(arg0) {
            const ret = arg0.finish();
            return ret;
        },
        __wbg_finish_ce44dd364873d960: function(arg0) {
            arg0.finish();
        },
        __wbg_firstChild_688cfa178fb4cc5b: function(arg0) {
            const ret = arg0.firstChild;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_firstScreenGlsl_0d0b8090faf96bd6: function(arg0) {
            const ret = firstScreenGlsl(arg0 !== 0);
            return ret;
        },
        __wbg_firstScreenProgram_4835fb6535817d9a: function(arg0, arg1, arg2, arg3) {
            firstScreenProgram(getStringFromWasm0(arg0, arg1), getStringFromWasm0(arg2, arg3));
        },
        __wbg_firstScreenPrograms_224536162ad14e48: function(arg0, arg1, arg2, arg3, arg4) {
            const ret = firstScreenPrograms(arg1 >>> 0, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_flush_035d534fb4a5d418: function(arg0) {
            arg0.flush();
        },
        __wbg_flush_04a07b68320459f4: function(arg0) {
            arg0.flush();
        },
        __wbg_focus_47bc399552d77bfa: function() { return handleError(function (arg0) {
            arg0.focus();
        }, arguments); },
        __wbg_framebufferRenderbuffer_a2ea40f8952d9ddf: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.framebufferRenderbuffer(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4);
        },
        __wbg_framebufferRenderbuffer_ab456241c15a259a: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.framebufferRenderbuffer(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4);
        },
        __wbg_framebufferTexture2D_e77f17c26e1b0e4f: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.framebufferTexture2D(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5);
        },
        __wbg_framebufferTexture2D_fe71388adaab0a04: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.framebufferTexture2D(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4, arg5);
        },
        __wbg_framebufferTextureLayer_073911c1ea8d823c: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.framebufferTextureLayer(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5);
        },
        __wbg_framebufferTextureMultiviewOVR_27c54ec9392ee776: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.framebufferTextureMultiviewOVR(arg1 >>> 0, arg2 >>> 0, arg3, arg4, arg5, arg6);
        },
        __wbg_from_771a5ef3412aa473: function(arg0) {
            const ret = Array.from(arg0);
            return ret;
        },
        __wbg_frontFace_19b73732a3749cdd: function(arg0, arg1) {
            arg0.frontFace(arg1 >>> 0);
        },
        __wbg_frontFace_da0c1329809faf2c: function(arg0, arg1) {
            arg0.frontFace(arg1 >>> 0);
        },
        __wbg_fullscreenElement_9b5f5391526ceb35: function(arg0) {
            const ret = arg0.fullscreenElement;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getAttribute_66d8b86d3b6ebf88: function(arg0, arg1, arg2, arg3) {
            const ret = arg1.getAttribute(getStringFromWasm0(arg2, arg3));
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getBoundingClientRect_ae727aef4c0bb590: function(arg0) {
            const ret = arg0.getBoundingClientRect();
            return ret;
        },
        __wbg_getBufferSubData_542a42bd06b2d7f2: function(arg0, arg1, arg2, arg3) {
            arg0.getBufferSubData(arg1 >>> 0, arg2, arg3);
        },
        __wbg_getComputedStyle_dee70e4bd4e7b460: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.getComputedStyle(arg1);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_4ffd840f262be757: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_52ce4bcb04b63dca: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_b61524f06960a3e2: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2), arg3);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getContext_c7edce255b18cfcb: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2), arg3);
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getCurrentTexture_5b3b4664f1a0f0ba: function() { return handleError(function (arg0) {
            const ret = arg0.getCurrentTexture();
            return ret;
        }, arguments); },
        __wbg_getData_e47e53c7aa74b099: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg1.getData(getStringFromWasm0(arg2, arg3));
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_getElementById_cc0e282340877abe: function(arg0, arg1, arg2) {
            const ret = arg0.getElementById(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getExtension_e97819bd35631604: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getExtension(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getIndexedParameter_4e992b42fdbb660a: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getIndexedParameter(arg1 >>> 0, arg2 >>> 0);
            return ret;
        }, arguments); },
        __wbg_getMappedRange_994d4158216e2d93: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getMappedRange(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_getParameter_bc948312ab5eea50: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.getParameter(arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_getParameter_f2b3ae478aad4ad1: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.getParameter(arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_getPreferredCanvasFormat_6125b207e1a7771c: function(arg0) {
            const ret = arg0.getPreferredCanvasFormat();
            return (__wbindgen_enum_GpuTextureFormat.indexOf(ret) + 1 || 102) - 1;
        },
        __wbg_getProgramInfoLog_5f225b8988511b37: function(arg0, arg1, arg2) {
            const ret = arg1.getProgramInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getProgramInfoLog_618ab827f807d56e: function(arg0, arg1, arg2) {
            const ret = arg1.getProgramInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getProgramParameter_b0a3487738d89907: function(arg0, arg1, arg2) {
            const ret = arg0.getProgramParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getProgramParameter_f05549e8200b530e: function(arg0, arg1, arg2) {
            const ret = arg0.getProgramParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getPropertyValue_0ae5a48121a1aea9: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg1.getPropertyValue(getStringFromWasm0(arg2, arg3));
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_getQueryParameter_8713f4584e80bbda: function(arg0, arg1, arg2) {
            const ret = arg0.getQueryParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getShaderInfoLog_5c19f55e3dc63d2e: function(arg0, arg1, arg2) {
            const ret = arg1.getShaderInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getShaderInfoLog_81b653afeeb993cc: function(arg0, arg1, arg2) {
            const ret = arg1.getShaderInfoLog(arg2);
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_getShaderParameter_3fd4c1d013467842: function(arg0, arg1, arg2) {
            const ret = arg0.getShaderParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getShaderParameter_8bf6962996775aef: function(arg0, arg1, arg2) {
            const ret = arg0.getShaderParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getSupportedExtensions_5e83adc75bea7d2c: function(arg0) {
            const ret = arg0.getSupportedExtensions();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getSupportedProfiles_a3fe18f1c3cf3b6b: function(arg0) {
            const ret = arg0.getSupportedProfiles();
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getSyncParameter_e6acf8dc06483a80: function(arg0, arg1, arg2) {
            const ret = arg0.getSyncParameter(arg1, arg2 >>> 0);
            return ret;
        },
        __wbg_getUniformBlockIndex_914a79d011e3a89a: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.getUniformBlockIndex(arg1, getStringFromWasm0(arg2, arg3));
            return ret;
        },
        __wbg_getUniformLocation_2f748d999bc68c05: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.getUniformLocation(arg1, getStringFromWasm0(arg2, arg3));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_getUniformLocation_5ee7b5188e84ed45: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.getUniformLocation(arg1, getStringFromWasm0(arg2, arg3));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_get_2d53ab26781f120d: function(arg0, arg1) {
            const ret = arg0.get(arg1);
            return ret;
        },
        __wbg_get_2d688887297fef9d: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_get_7fc740d84c515190: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_get_d3419ac77eb175f9: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_get_f60da4b03334108f: function() { return handleError(function (arg0, arg1) {
            const ret = Reflect.get(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_get_unchecked_d336d9096ad9175f: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_go_2f6d71ca2480b349: function() { return handleError(function (arg0, arg1) {
            arg0.go(arg1);
        }, arguments); },
        __wbg_gpu_fc3a839dae4a92a9: function(arg0) {
            const ret = arg0.gpu;
            return ret;
        },
        __wbg_hasAttribute_3d764ffaa0893482: function(arg0, arg1, arg2) {
            const ret = arg0.hasAttribute(getStringFromWasm0(arg1, arg2));
            return ret;
        },
        __wbg_hasFocus_1760ef476ed44a44: function() { return handleError(function (arg0) {
            const ret = arg0.hasFocus();
            return ret;
        }, arguments); },
        __wbg_has_21ea7ef3ee44f690: function(arg0, arg1, arg2) {
            const ret = arg0.has(getStringFromWasm0(arg1, arg2));
            return ret;
        },
        __wbg_hash_f4361326eb0c66bf: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.hash;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_height_49b391cff3dc4a7f: function(arg0) {
            const ret = arg0.height;
            return ret;
        },
        __wbg_height_63023efcb66f3b86: function(arg0) {
            const ret = arg0.height;
            return ret;
        },
        __wbg_height_66c4024b56e617bc: function(arg0) {
            const ret = arg0.height;
            return ret;
        },
        __wbg_hidden_35627356eb501d82: function(arg0) {
            const ret = arg0.hidden;
            return ret;
        },
        __wbg_history_94fe550802a4c862: function() { return handleError(function (arg0) {
            const ret = arg0.history;
            return ret;
        }, arguments); },
        __wbg_id_8140ed1899b54381: function(arg0, arg1) {
            const ret = arg1.id;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_includes_ff30558a33ab492e: function(arg0, arg1, arg2) {
            const ret = arg0.includes(arg1, arg2);
            return ret;
        },
        __wbg_info_13f74add3f97a67d: function(arg0) {
            const ret = arg0.info;
            return ret;
        },
        __wbg_innerHeight_4e079eafa5103cc1: function() { return handleError(function (arg0) {
            const ret = arg0.innerHeight;
            return ret;
        }, arguments); },
        __wbg_innerWidth_ce44f05da04fbff8: function() { return handleError(function (arg0) {
            const ret = arg0.innerWidth;
            return ret;
        }, arguments); },
        __wbg_insertBefore_38c19142703dd69c: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.insertBefore(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_instanceof_BatteryManager_fb4ce6c8f30714a8: function(arg0) {
            let result;
            try {
                result = arg0 instanceof BatteryManager;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Blob_3568ec43cd919953: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Blob;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_CanvasRenderingContext2d_c87459d3b2df16b2: function(arg0) {
            let result;
            try {
                result = arg0 instanceof CanvasRenderingContext2D;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_ClipboardEvent_35cdde19df557f18: function(arg0) {
            let result;
            try {
                result = arg0 instanceof ClipboardEvent;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Element_a774e428da2f8974: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Element;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuError_b87635191e54aeeb: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuInternalError_3abb221e655ea7ac: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUInternalError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuOutOfMemoryError_cafedae617ed0497: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUOutOfMemoryError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuValidationError_16538b1da3a1a052: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUValidationError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_HtmlCanvasElement_fd1ff43a22265e2f: function(arg0) {
            let result;
            try {
                result = arg0 instanceof HTMLCanvasElement;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_HtmlElement_06240f2f56c5aa38: function(arg0) {
            let result;
            try {
                result = arg0 instanceof HTMLElement;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_HtmlInputElement_bda489491ec43f55: function(arg0) {
            let result;
            try {
                result = arg0 instanceof HTMLInputElement;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_HtmlTextAreaElement_65fc3f3ea26328f7: function(arg0) {
            let result;
            try {
                result = arg0 instanceof HTMLTextAreaElement;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Int32Array_442c4f99dfffb018: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Int32Array;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_KeyboardEvent_74f6132f474727a5: function(arg0) {
            let result;
            try {
                result = arg0 instanceof KeyboardEvent;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Map_20b28558888621cc: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Map;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Promise_ae604348054a7a8a: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Promise;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_WebGl2RenderingContext_039f60361c880096: function(arg0) {
            let result;
            try {
                result = arg0 instanceof WebGL2RenderingContext;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_Window_e13d1aa68bf947d7: function(arg0) {
            let result;
            try {
                result = arg0 instanceof Window;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_invalidateFramebuffer_78451ffe73f2269c: function() { return handleError(function (arg0, arg1, arg2) {
            arg0.invalidateFramebuffer(arg1 >>> 0, arg2);
        }, arguments); },
        __wbg_isComposing_9d1d5ba32186595f: function(arg0) {
            const ret = arg0.isComposing;
            return ret;
        },
        __wbg_isFallbackAdapter_82809467e17f72dc: function(arg0) {
            const ret = arg0.isFallbackAdapter;
            return ret;
        },
        __wbg_isPrimary_639e12ec119f444a: function(arg0) {
            const ret = arg0.isPrimary;
            return ret;
        },
        __wbg_is_1cee7bc35f8a4162: function(arg0, arg1) {
            const ret = Object.is(arg0, arg1);
            return ret;
        },
        __wbg_keyCode_2b9c922e547e322b: function(arg0) {
            const ret = arg0.keyCode;
            return ret;
        },
        __wbg_key_dc8e49572b6cc25b: function(arg0, arg1) {
            const ret = arg1.key;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_label_a419b4eeb6eafcd9: function(arg0, arg1) {
            const ret = arg1.label;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_left_bab5ef66fc631ddd: function(arg0) {
            const ret = arg0.left;
            return ret;
        },
        __wbg_length_8630ac601aeae81c: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_b759258cbcb7eee4: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_e8413ca13cdeff3c: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_f910e4387e9c59ad: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_level_0b46921adee59eb5: function(arg0) {
            const ret = arg0.level;
            return ret;
        },
        __wbg_limits_177eb2574909f610: function(arg0) {
            const ret = arg0.limits;
            return ret;
        },
        __wbg_limits_804be14bc6038759: function(arg0) {
            const ret = arg0.limits;
            return ret;
        },
        __wbg_linkProgram_baec66a5bb081107: function(arg0, arg1) {
            arg0.linkProgram(arg1);
        },
        __wbg_linkProgram_d1bf0b7c3a3c6d07: function(arg0, arg1) {
            arg0.linkProgram(arg1);
        },
        __wbg_loadGpuCache_22dd9092d12dfd1a: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            const ret = loadGpuCache(getStringFromWasm0(arg0, arg1), getStringFromWasm0(arg2, arg3), getStringFromWasm0(arg4, arg5), getStringFromWasm0(arg6, arg7));
            return ret;
        },
        __wbg_location_72d44f687d2c143c: function(arg0) {
            const ret = arg0.location;
            return ret;
        },
        __wbg_lost_fd85a9bb34be1e4e: function(arg0) {
            const ret = arg0.lost;
            return ret;
        },
        __wbg_mapAsync_790a3fa0d5740436: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.mapAsync(arg1 >>> 0, arg2, arg3);
            return ret;
        },
        __wbg_matchMedia_da469039210a3bc8: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.matchMedia(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_matches_5cdfb7819f4a3560: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.matches(getStringFromWasm0(arg1, arg2));
            return ret;
        }, arguments); },
        __wbg_matches_8bcc1388bf3e63ba: function(arg0) {
            const ret = arg0.matches;
            return ret;
        },
        __wbg_maxBindGroupsPlusVertexBuffers_6bca6df76fe9f637: function(arg0) {
            const ret = arg0.maxBindGroupsPlusVertexBuffers;
            return ret;
        },
        __wbg_maxBindGroups_15ef528051482012: function(arg0) {
            const ret = arg0.maxBindGroups;
            return ret;
        },
        __wbg_maxBindingsPerBindGroup_d4c5a4d032113c66: function(arg0) {
            const ret = arg0.maxBindingsPerBindGroup;
            return ret;
        },
        __wbg_maxBufferSize_da4c94cd2028bf38: function(arg0) {
            const ret = arg0.maxBufferSize;
            return ret;
        },
        __wbg_maxColorAttachmentBytesPerSample_5887914132da814c: function(arg0) {
            const ret = arg0.maxColorAttachmentBytesPerSample;
            return ret;
        },
        __wbg_maxColorAttachments_802080693238fae8: function(arg0) {
            const ret = arg0.maxColorAttachments;
            return ret;
        },
        __wbg_maxComputeInvocationsPerWorkgroup_8422b5b284256624: function(arg0) {
            const ret = arg0.maxComputeInvocationsPerWorkgroup;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeX_65637fe71c6c5045: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeX;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeY_b2d21409b18170b7: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeY;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeZ_e5c9b7c696715a62: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeZ;
            return ret;
        },
        __wbg_maxComputeWorkgroupStorageSize_a9150e34075d1f0b: function(arg0) {
            const ret = arg0.maxComputeWorkgroupStorageSize;
            return ret;
        },
        __wbg_maxComputeWorkgroupsPerDimension_3adc3a00455d76d1: function(arg0) {
            const ret = arg0.maxComputeWorkgroupsPerDimension;
            return ret;
        },
        __wbg_maxDynamicStorageBuffersPerPipelineLayout_9d68d61c7ea50c25: function(arg0) {
            const ret = arg0.maxDynamicStorageBuffersPerPipelineLayout;
            return ret;
        },
        __wbg_maxDynamicUniformBuffersPerPipelineLayout_49a028db31d70b00: function(arg0) {
            const ret = arg0.maxDynamicUniformBuffersPerPipelineLayout;
            return ret;
        },
        __wbg_maxInterStageShaderVariables_25116925f9c1d976: function(arg0) {
            const ret = arg0.maxInterStageShaderVariables;
            return ret;
        },
        __wbg_maxSampledTexturesPerShaderStage_17f0863795608210: function(arg0) {
            const ret = arg0.maxSampledTexturesPerShaderStage;
            return ret;
        },
        __wbg_maxSamplersPerShaderStage_6751f7551799563c: function(arg0) {
            const ret = arg0.maxSamplersPerShaderStage;
            return ret;
        },
        __wbg_maxStorageBufferBindingSize_08e2893d22653124: function(arg0) {
            const ret = arg0.maxStorageBufferBindingSize;
            return ret;
        },
        __wbg_maxStorageBuffersInFragmentStage_57bc92be84e245fa: function(arg0) {
            const ret = arg0.maxStorageBuffersInFragmentStage;
            return ret;
        },
        __wbg_maxStorageBuffersInVertexStage_d1d6f0fd69e528a3: function(arg0) {
            const ret = arg0.maxStorageBuffersInVertexStage;
            return ret;
        },
        __wbg_maxStorageBuffersPerShaderStage_aeb365212f6d0ae5: function(arg0) {
            const ret = arg0.maxStorageBuffersPerShaderStage;
            return ret;
        },
        __wbg_maxStorageTexturesInFragmentStage_c8faf8b208b5615f: function(arg0) {
            const ret = arg0.maxStorageTexturesInFragmentStage;
            return ret;
        },
        __wbg_maxStorageTexturesInVertexStage_c531894be2c2f1e5: function(arg0) {
            const ret = arg0.maxStorageTexturesInVertexStage;
            return ret;
        },
        __wbg_maxStorageTexturesPerShaderStage_1c80e124df85e9a4: function(arg0) {
            const ret = arg0.maxStorageTexturesPerShaderStage;
            return ret;
        },
        __wbg_maxTextureArrayLayers_edfe294f00adf3a9: function(arg0) {
            const ret = arg0.maxTextureArrayLayers;
            return ret;
        },
        __wbg_maxTextureDimension1D_a5f0c1187702c4e3: function(arg0) {
            const ret = arg0.maxTextureDimension1D;
            return ret;
        },
        __wbg_maxTextureDimension2D_75849b4e20f95e57: function(arg0) {
            const ret = arg0.maxTextureDimension2D;
            return ret;
        },
        __wbg_maxTextureDimension3D_c4bcef8515e4dc2f: function(arg0) {
            const ret = arg0.maxTextureDimension3D;
            return ret;
        },
        __wbg_maxUniformBufferBindingSize_aa750d562bf01d9f: function(arg0) {
            const ret = arg0.maxUniformBufferBindingSize;
            return ret;
        },
        __wbg_maxUniformBuffersPerShaderStage_015f0c266d5ed89c: function(arg0) {
            const ret = arg0.maxUniformBuffersPerShaderStage;
            return ret;
        },
        __wbg_maxVertexAttributes_a364a8ee39e35eb1: function(arg0) {
            const ret = arg0.maxVertexAttributes;
            return ret;
        },
        __wbg_maxVertexBufferArrayStride_c6f256d1d80990ad: function(arg0) {
            const ret = arg0.maxVertexBufferArrayStride;
            return ret;
        },
        __wbg_maxVertexBuffers_f0762b2441c85ab8: function(arg0) {
            const ret = arg0.maxVertexBuffers;
            return ret;
        },
        __wbg_message_5dd5b8fbe4d2613d: function(arg0, arg1) {
            const ret = arg1.message;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_message_84d48df72376c789: function(arg0, arg1) {
            const ret = arg1.message;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_metaKey_71e5a894bb3755e2: function(arg0) {
            const ret = arg0.metaKey;
            return ret;
        },
        __wbg_metaKey_b21d972499e91b52: function(arg0) {
            const ret = arg0.metaKey;
            return ret;
        },
        __wbg_minStorageBufferOffsetAlignment_8b6d4512f82afc5e: function(arg0) {
            const ret = arg0.minStorageBufferOffsetAlignment;
            return ret;
        },
        __wbg_minUniformBufferOffsetAlignment_911f61c84d372986: function(arg0) {
            const ret = arg0.minUniformBufferOffsetAlignment;
            return ret;
        },
        __wbg_name_7e3be82d91b7ea74: function(arg0, arg1) {
            const ret = arg1.name;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_navigator_23cd02b802c98eee: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_navigator_7fc364f1deea8613: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_new_47440762304a86e7: function(arg0) {
            const ret = new Uint8Array(arg0);
            return ret;
        },
        __wbg_new_6c8302ee24a11b7b: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_814b620467f04fed: function() { return handleError(function (arg0, arg1) {
            const ret = new OffscreenCanvas(arg0 >>> 0, arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_new_94914f37b8cd0451: function() {
            const ret = new Map();
            return ret;
        },
        __wbg_new_bb74001155cb8ca8: function() {
            const ret = new Error();
            return ret;
        },
        __wbg_new_faf1c9a2329cf89c: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_new_from_slice_b5529499a248b8b0: function(arg0, arg1) {
            const ret = new Uint8Array(getArrayU8FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_typed_53e9d24a6676363a: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_typed_f67d2741c99cb848: function(arg0, arg1) {
            try {
                var state0 = {a: arg0, b: arg1};
                var cb0 = (arg0, arg1) => {
                    const a = state0.a;
                    state0.a = 0;
                    try {
                        return wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___js_sys_b50a7426fd1122ac___Function_fn_wasm_bindgen_1e77a9456c7d899d___JsValue_____wasm_bindgen_1e77a9456c7d899d___sys__Undefined___js_sys_b50a7426fd1122ac___Function_fn_wasm_bindgen_1e77a9456c7d899d___JsValue_____wasm_bindgen_1e77a9456c7d899d___sys__Undefined_______true_(a, state0.b, arg0, arg1);
                    } finally {
                        state0.a = a;
                    }
                };
                const ret = new Promise(cb0);
                return ret;
            } finally {
                state0.a = 0;
            }
        },
        __wbg_new_with_byte_offset_and_length_0449c8b02235ea1c: function(arg0, arg1, arg2) {
            const ret = new Uint8Array(arg0, arg1 >>> 0, arg2 >>> 0);
            return ret;
        },
        __wbg_new_with_str_sequence_and_options_f28a6c031f6718b8: function() { return handleError(function (arg0, arg1) {
            const ret = new Blob(arg0, arg1);
            return ret;
        }, arguments); },
        __wbg_new_with_u8_clamped_array_and_sh_5c1660ecd5b1bd5b: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = new ImageData(getClampedArrayU8FromWasm0(arg0, arg1), arg2 >>> 0, arg3 >>> 0);
            return ret;
        }, arguments); },
        __wbg_now_e7c6795a7f81e10f: function(arg0) {
            const ret = arg0.now();
            return ret;
        },
        __wbg_of_298433cef350a21f: function(arg0) {
            const ret = Array.of(arg0);
            return ret;
        },
        __wbg_onLine_0750de476dd4aa60: function(arg0) {
            const ret = arg0.onLine;
            return ret;
        },
        __wbg_onSubmittedWorkDone_023eba429e3266c6: function(arg0) {
            const ret = arg0.onSubmittedWorkDone();
            return ret;
        },
        __wbg_open_abc6e892c755aa9a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            const ret = arg0.open(getStringFromWasm0(arg1, arg2), getStringFromWasm0(arg3, arg4));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_outerHeight_b40839fbf6e2b916: function() { return handleError(function (arg0) {
            const ret = arg0.outerHeight;
            return ret;
        }, arguments); },
        __wbg_outerWidth_40ac874a9a210a4d: function() { return handleError(function (arg0) {
            const ret = arg0.outerWidth;
            return ret;
        }, arguments); },
        __wbg_ownerDocument_02b281b178f6dcb0: function(arg0) {
            const ret = arg0.ownerDocument;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_parentNode_ebd198b217956901: function(arg0) {
            const ret = arg0.parentNode;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_pathname_efeeaed544907c39: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.pathname;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_performance_7e4e4494fdc9d07a: function(arg0) {
            const ret = arg0.performance;
            return ret;
        },
        __wbg_pixelStorei_3be5b49dd2f6b227: function(arg0, arg1, arg2) {
            arg0.pixelStorei(arg1 >>> 0, arg2);
        },
        __wbg_pixelStorei_4e683538ee5a404b: function(arg0, arg1, arg2) {
            arg0.pixelStorei(arg1 >>> 0, arg2);
        },
        __wbg_platform_0dc0e99f2c829137: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.platform;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_pointerId_1186a6c5ac75997f: function(arg0) {
            const ret = arg0.pointerId;
            return ret;
        },
        __wbg_pointerType_0451e165d25f860f: function(arg0, arg1) {
            const ret = arg1.pointerType;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_polygonOffset_77311ad8b4c399b1: function(arg0, arg1, arg2) {
            arg0.polygonOffset(arg1, arg2);
        },
        __wbg_polygonOffset_dc8f33b7653ea718: function(arg0, arg1, arg2) {
            arg0.polygonOffset(arg1, arg2);
        },
        __wbg_popErrorScope_528bb7772cc30762: function(arg0) {
            const ret = arg0.popErrorScope();
            return ret;
        },
        __wbg_prepend_44cd400d41dcfa29: function() { return handleError(function (arg0, arg1) {
            arg0.prepend(arg1);
        }, arguments); },
        __wbg_preventDefault_14833ea7ff4143f8: function(arg0) {
            arg0.preventDefault();
        },
        __wbg_prototypesetcall_834ef89793389d58: function(arg0, arg1, arg2) {
            Int32Array.prototype.set.call(getArrayI32FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_bbd428f999d16198: function(arg0, arg1, arg2) {
            Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
        },
        __wbg_pushErrorScope_fb0fe8c40ccf3558: function(arg0, arg1) {
            arg0.pushErrorScope(__wbindgen_enum_GpuErrorFilter[arg1]);
        },
        __wbg_pushState_381b0b0ae99bb382: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.pushState(arg1, getStringFromWasm0(arg2, arg3), arg4 === 0 ? undefined : getStringFromWasm0(arg4, arg5));
        }, arguments); },
        __wbg_push_21a3ecbc3ed077b5: function(arg0, arg1) {
            const ret = arg0.push(arg1);
            return ret;
        },
        __wbg_putImageData_ea37d4fbaf4a0edf: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.putImageData(arg1, arg2, arg3);
        }, arguments); },
        __wbg_queryCounterEXT_8db68f4e461aed97: function(arg0, arg1, arg2) {
            arg0.queryCounterEXT(arg1, arg2 >>> 0);
        },
        __wbg_querySelectorAll_2e8abd9a043a59cf: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.querySelectorAll(getStringFromWasm0(arg1, arg2));
            return ret;
        }, arguments); },
        __wbg_querySelector_1bb510490c275978: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.querySelector(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_querySelector_af13a468ff5993e7: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.querySelector(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_queueMicrotask_843aafe15bfde377: function(arg0) {
            queueMicrotask(arg0);
        },
        __wbg_queueMicrotask_ecc9d783687d74a2: function(arg0) {
            const ret = arg0.queueMicrotask;
            return ret;
        },
        __wbg_queue_948e796fa7fe0e15: function(arg0) {
            const ret = arg0.queue;
            return ret;
        },
        __wbg_race_303c29e0e79f40c0: function(arg0) {
            const ret = Promise.race(arg0);
            return ret;
        },
        __wbg_readBuffer_0b878c34d4a6b0f5: function(arg0, arg1) {
            arg0.readBuffer(arg1 >>> 0);
        },
        __wbg_readPixels_1835a87126b3f0a1: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            arg0.readPixels(arg1, arg2, arg3, arg4, arg5 >>> 0, arg6 >>> 0, arg7);
        }, arguments); },
        __wbg_readPixels_42cb8027c3647df6: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            arg0.readPixels(arg1, arg2, arg3, arg4, arg5 >>> 0, arg6 >>> 0, arg7);
        }, arguments); },
        __wbg_readPixels_9efcb5b548b3be4f: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7) {
            arg0.readPixels(arg1, arg2, arg3, arg4, arg5 >>> 0, arg6 >>> 0, arg7);
        }, arguments); },
        __wbg_readText_4f0cc9a5fb61b24f: function(arg0) {
            const ret = arg0.readText();
            return ret;
        },
        __wbg_reason_ae6a603d8304da50: function(arg0) {
            const ret = arg0.reason;
            return (__wbindgen_enum_GpuDeviceLostReason.indexOf(ret) + 1 || 3) - 1;
        },
        __wbg_releasePointerCapture_5b25062342c378b3: function() { return handleError(function (arg0, arg1) {
            arg0.releasePointerCapture(arg1);
        }, arguments); },
        __wbg_removeAttribute_ccfe4280b03351c5: function() { return handleError(function (arg0, arg1, arg2) {
            arg0.removeAttribute(getStringFromWasm0(arg1, arg2));
        }, arguments); },
        __wbg_removeEventListener_350c9cbb9cae4390: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.removeEventListener(getStringFromWasm0(arg1, arg2), arg3);
        }, arguments); },
        __wbg_remove_2550ded662e2a6da: function(arg0) {
            arg0.remove();
        },
        __wbg_renderbufferStorageMultisample_b8b8a2ff6f7558bf: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.renderbufferStorageMultisample(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_renderbufferStorage_503dc7981b3d4f3d: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.renderbufferStorage(arg1 >>> 0, arg2 >>> 0, arg3, arg4);
        },
        __wbg_renderbufferStorage_879a3a5c5c894d31: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.renderbufferStorage(arg1 >>> 0, arg2 >>> 0, arg3, arg4);
        },
        __wbg_repeat_82ca46f66d336066: function(arg0) {
            const ret = arg0.repeat;
            return ret;
        },
        __wbg_replaceChild_b501770682e141bf: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.replaceChild(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_replaceState_b3ca1429945f3800: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.replaceState(arg1, getStringFromWasm0(arg2, arg3), arg4 === 0 ? undefined : getStringFromWasm0(arg4, arg5));
        }, arguments); },
        __wbg_requestAdapter_05b10abdb8381d48: function(arg0, arg1) {
            const ret = arg0.requestAdapter(arg1);
            return ret;
        },
        __wbg_requestAnimationFrame_91cb0d2a59e36d09: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.requestAnimationFrame(arg1);
            return ret;
        }, arguments); },
        __wbg_requestDevice_01a422d8de3e234f: function(arg0, arg1) {
            const ret = arg0.requestDevice(arg1);
            return ret;
        },
        __wbg_requestFullscreen_3beb6a26fa24b918: function() { return handleError(function (arg0) {
            arg0.requestFullscreen();
        }, arguments); },
        __wbg_requestIdleCallback_d533bc4fb0834478: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.requestIdleCallback(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_requestIdleCallback_e41190c06658be68: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.requestIdleCallback(arg1);
            return ret;
        }, arguments); },
        __wbg_resizeTo_e6ab7cbf6313bbd7: function() { return handleError(function (arg0, arg1, arg2) {
            arg0.resizeTo(arg1, arg2);
        }, arguments); },
        __wbg_resolve_7beb272f3dce1fba: function(arg0) {
            const ret = Promise.resolve(arg0);
            return ret;
        },
        __wbg_samplerParameterf_3aefee798e4a894e: function(arg0, arg1, arg2, arg3) {
            arg0.samplerParameterf(arg1, arg2 >>> 0, arg3);
        },
        __wbg_samplerParameteri_80f4c2bde71bd14c: function(arg0, arg1, arg2, arg3) {
            arg0.samplerParameteri(arg1, arg2 >>> 0, arg3);
        },
        __wbg_saveGpuCacheBlob_dd7a0b39395d5b79: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            saveGpuCacheBlob(getStringFromWasm0(arg0, arg1), getStringFromWasm0(arg2, arg3), getStringFromWasm0(arg4, arg5), getStringFromWasm0(arg6, arg7), getArrayU8FromWasm0(arg8, arg9));
        },
        __wbg_scissor_40014a41894e0f42: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.scissor(arg1, arg2, arg3, arg4);
        },
        __wbg_scissor_c69057f331472487: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.scissor(arg1, arg2, arg3, arg4);
        },
        __wbg_search_9a4000e698b858d3: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.search;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_selectionDirection_195ae3ef90bed89e: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.selectionDirection;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_selectionDirection_5f3f29e3a9934c05: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.selectionDirection;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_selectionEnd_844a137ee3c47ae8: function() { return handleError(function (arg0) {
            const ret = arg0.selectionEnd;
            return isLikeNone(ret) ? Number.MAX_SAFE_INTEGER : (ret) >>> 0;
        }, arguments); },
        __wbg_selectionEnd_895f629ed6a454e0: function() { return handleError(function (arg0) {
            const ret = arg0.selectionEnd;
            return isLikeNone(ret) ? Number.MAX_SAFE_INTEGER : (ret) >>> 0;
        }, arguments); },
        __wbg_selectionStart_770a5f0b31337ab0: function() { return handleError(function (arg0) {
            const ret = arg0.selectionStart;
            return isLikeNone(ret) ? Number.MAX_SAFE_INTEGER : (ret) >>> 0;
        }, arguments); },
        __wbg_selectionStart_7c040d0dd239cf66: function() { return handleError(function (arg0) {
            const ret = arg0.selectionStart;
            return isLikeNone(ret) ? Number.MAX_SAFE_INTEGER : (ret) >>> 0;
        }, arguments); },
        __wbg_setAttribute_5fe717852975bc3c: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.setAttribute(getStringFromWasm0(arg1, arg2), getStringFromWasm0(arg3, arg4));
        }, arguments); },
        __wbg_setBindGroup_4dd7ed4adf74fadc: function(arg0, arg1, arg2) {
            arg0.setBindGroup(arg1 >>> 0, arg2);
        },
        __wbg_setBindGroup_eaa04d4cd3933a84: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
        }, arguments); },
        __wbg_setData_7e6f8e0a74a62e88: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.setData(getStringFromWasm0(arg1, arg2), getStringFromWasm0(arg3, arg4));
        }, arguments); },
        __wbg_setIndexBuffer_802f48c5181e0c66: function(arg0, arg1, arg2, arg3) {
            arg0.setIndexBuffer(arg1, __wbindgen_enum_GpuIndexFormat[arg2], arg3);
        },
        __wbg_setIndexBuffer_d9cb24de290b153c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.setIndexBuffer(arg1, __wbindgen_enum_GpuIndexFormat[arg2], arg3, arg4);
        },
        __wbg_setPipeline_7ae8d33e18b2335e: function(arg0, arg1) {
            arg0.setPipeline(arg1);
        },
        __wbg_setPointerCapture_041109749f751c42: function() { return handleError(function (arg0, arg1) {
            arg0.setPointerCapture(arg1);
        }, arguments); },
        __wbg_setProperty_7aa282a8694fc8fb: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.setProperty(getStringFromWasm0(arg1, arg2), getStringFromWasm0(arg3, arg4));
        }, arguments); },
        __wbg_setScissorRect_dbc920d2ebb95282: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.setScissorRect(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_setSelectionRange_1b2782bb3f40ea64: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.setSelectionRange(arg1 >>> 0, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
        }, arguments); },
        __wbg_setSelectionRange_b15b1a8f558fe1ba: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.setSelectionRange(arg1 >>> 0, arg2 >>> 0, getStringFromWasm0(arg3, arg4));
        }, arguments); },
        __wbg_setStencilReference_6818f85c00ab352d: function(arg0, arg1) {
            arg0.setStencilReference(arg1 >>> 0);
        },
        __wbg_setTimeout_7cb1d162df59ce43: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.setTimeout(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_setVertexBuffer_030ebb9d3566c7d1: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3, arg4);
        },
        __wbg_setVertexBuffer_534f2d8ca0457182: function(arg0, arg1, arg2, arg3) {
            arg0.setVertexBuffer(arg1 >>> 0, arg2, arg3);
        },
        __wbg_setViewport_0d96335f6ead8628: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.setViewport(arg1, arg2, arg3, arg4, arg5, arg6);
        },
        __wbg_set_0070b962dc36f994: function(arg0, arg1, arg2) {
            const ret = arg0.set(arg1, arg2);
            return ret;
        },
        __wbg_set_3912bdb7f7ef34c4: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = Reflect.set(arg0, arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_set_97747964ef13481b: function(arg0, arg1, arg2) {
            arg0.set(arg1, arg2 >>> 0);
        },
        __wbg_set_a_b0dc88be045057ad: function(arg0, arg1) {
            arg0.a = arg1;
        },
        __wbg_set_access_c2fef1a7d8b99a23: function(arg0, arg1) {
            arg0.access = __wbindgen_enum_GpuStorageTextureAccess[arg1];
        },
        __wbg_set_address_mode_u_ff5fab614843fb60: function(arg0, arg1) {
            arg0.addressModeU = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_address_mode_v_6139eb995a3c2f7b: function(arg0, arg1) {
            arg0.addressModeV = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_address_mode_w_cbddb2e767640e15: function(arg0, arg1) {
            arg0.addressModeW = __wbindgen_enum_GpuAddressMode[arg1];
        },
        __wbg_set_alpha_450e4c1f2103c37e: function(arg0, arg1) {
            arg0.alpha = arg1;
        },
        __wbg_set_alpha_mode_f7dc44cf4d952fd0: function(arg0, arg1) {
            arg0.alphaMode = __wbindgen_enum_GpuCanvasAlphaMode[arg1];
        },
        __wbg_set_alpha_to_coverage_enabled_4696fd325ba64eef: function(arg0, arg1) {
            arg0.alphaToCoverageEnabled = arg1 !== 0;
        },
        __wbg_set_array_layer_count_971b008fc5338b6e: function(arg0, arg1) {
            arg0.arrayLayerCount = arg1 >>> 0;
        },
        __wbg_set_array_stride_f64_f41929fc00cfcf76: function(arg0, arg1) {
            arg0.arrayStride = arg1;
        },
        __wbg_set_aspect_13b2fb0afbedc9bf: function(arg0, arg1) {
            arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
        },
        __wbg_set_aspect_4b47978387eea782: function(arg0, arg1) {
            arg0.aspect = __wbindgen_enum_GpuTextureAspect[arg1];
        },
        __wbg_set_attributes_7952888db1abd778: function(arg0, arg1, arg2) {
            arg0.attributes = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_b_2415baf70e9c4033: function(arg0, arg1) {
            arg0.b = arg1;
        },
        __wbg_set_base_array_layer_acddf1b548370b14: function(arg0, arg1) {
            arg0.baseArrayLayer = arg1 >>> 0;
        },
        __wbg_set_base_mip_level_3b46496c95364c3c: function(arg0, arg1) {
            arg0.baseMipLevel = arg1 >>> 0;
        },
        __wbg_set_beginning_of_pass_write_index_99d30480d902e178: function(arg0, arg1) {
            arg0.beginningOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_bind_group_layouts_312b80c9f34e9312: function(arg0, arg1, arg2) {
            arg0.bindGroupLayouts = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_binding_8818205ec89ed6db: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_binding_a539d71df260a615: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_blend_4715c8f0a1acd365: function(arg0, arg1) {
            arg0.blend = arg1;
        },
        __wbg_set_buffer_279940b3e8641ac8: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffer_63ff92fa5e37cdcb: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffer_6bd7bfb1eb59c9e2: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffers_19c94720bdf57757: function(arg0, arg1, arg2) {
            arg0.buffers = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_bytes_per_row_072a7a60d64a075e: function(arg0, arg1) {
            arg0.bytesPerRow = arg1 >>> 0;
        },
        __wbg_set_bytes_per_row_0766f7ee7771c38e: function(arg0, arg1) {
            arg0.bytesPerRow = arg1 >>> 0;
        },
        __wbg_set_className_4fe81083cad11bf1: function(arg0, arg1, arg2) {
            arg0.className = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_clear_value_gpu_color_dict_5d8aca0b7e914b45: function(arg0, arg1) {
            arg0.clearValue = arg1;
        },
        __wbg_set_code_2088175dfff51a5a: function(arg0, arg1, arg2) {
            arg0.code = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_color_4456ef34401e24d9: function(arg0, arg1) {
            arg0.color = arg1;
        },
        __wbg_set_color_attachments_e2d51b4eebf61516: function(arg0, arg1, arg2) {
            arg0.colorAttachments = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_compare_b8b6c78d1be8b088: function(arg0, arg1) {
            arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_compare_dfa8f852f0406df4: function(arg0, arg1) {
            arg0.compare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_count_795a4540e6d681bf: function(arg0, arg1) {
            arg0.count = arg1 >>> 0;
        },
        __wbg_set_cssText_39bf75040c161cdc: function(arg0, arg1, arg2) {
            arg0.cssText = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_cull_mode_1ff184e3d5b9971c: function(arg0, arg1) {
            arg0.cullMode = __wbindgen_enum_GpuCullMode[arg1];
        },
        __wbg_set_default_queue_d1f7f971af93b4ca: function(arg0, arg1) {
            arg0.defaultQueue = arg1;
        },
        __wbg_set_depth_bias_b4fbd88bb4e86d53: function(arg0, arg1) {
            arg0.depthBias = arg1;
        },
        __wbg_set_depth_bias_clamp_16715493139a849a: function(arg0, arg1) {
            arg0.depthBiasClamp = arg1;
        },
        __wbg_set_depth_bias_slope_scale_3c100cf81d822762: function(arg0, arg1) {
            arg0.depthBiasSlopeScale = arg1;
        },
        __wbg_set_depth_clear_value_e5411d9d187276cf: function(arg0, arg1) {
            arg0.depthClearValue = arg1;
        },
        __wbg_set_depth_compare_9b4db8d1995244bb: function(arg0, arg1) {
            arg0.depthCompare = __wbindgen_enum_GpuCompareFunction[arg1];
        },
        __wbg_set_depth_fail_op_c9dce0283d750258: function(arg0, arg1) {
            arg0.depthFailOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_depth_load_op_233aa250df8d05da: function(arg0, arg1) {
            arg0.depthLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_depth_or_array_layers_f665eb3035366e99: function(arg0, arg1) {
            arg0.depthOrArrayLayers = arg1 >>> 0;
        },
        __wbg_set_depth_read_only_ee98bbebec2ec740: function(arg0, arg1) {
            arg0.depthReadOnly = arg1 !== 0;
        },
        __wbg_set_depth_slice_38ac420f9e036e2a: function(arg0, arg1) {
            arg0.depthSlice = arg1 >>> 0;
        },
        __wbg_set_depth_stencil_81a4eef5f154ba62: function(arg0, arg1) {
            arg0.depthStencil = arg1;
        },
        __wbg_set_depth_stencil_attachment_ab297d7fdb5b052a: function(arg0, arg1) {
            arg0.depthStencilAttachment = arg1;
        },
        __wbg_set_depth_store_op_04633470b709265b: function(arg0, arg1) {
            arg0.depthStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_depth_write_enabled_8f39d3e9946efac5: function(arg0, arg1) {
            arg0.depthWriteEnabled = arg1 !== 0;
        },
        __wbg_set_device_634842ca66bb6407: function(arg0, arg1) {
            arg0.device = arg1;
        },
        __wbg_set_dimension_3b3ca3192a1e29f7: function(arg0, arg1) {
            arg0.dimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_dimension_b26ea2d34b2ae59e: function(arg0, arg1) {
            arg0.dimension = __wbindgen_enum_GpuTextureDimension[arg1];
        },
        __wbg_set_dropEffect_c4abacce84ef8ef9: function(arg0, arg1, arg2) {
            arg0.dropEffect = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_dst_factor_470d1c978683c97c: function(arg0, arg1) {
            arg0.dstFactor = __wbindgen_enum_GpuBlendFactor[arg1];
        },
        __wbg_set_end_of_pass_write_index_0a06d714475c9ae2: function(arg0, arg1) {
            arg0.endOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_entries_7dfd34963a71bbd9: function(arg0, arg1, arg2) {
            arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_entries_a381be4b083ad92d: function(arg0, arg1, arg2) {
            arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_c01a1dcc2b51b52d: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_d03881c4e591a524: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_external_texture_ad9a4b30ddcf2788: function(arg0, arg1) {
            arg0.externalTexture = arg1;
        },
        __wbg_set_fail_op_eeb461125e660b73: function(arg0, arg1) {
            arg0.failOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_format_9fb7847a65c96617: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_a5cbea913cf1d9a3: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_a9085b5967789220: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_ab40d35d99e121c1: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_c371188a7a95c01e: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuVertexFormat[arg1];
        },
        __wbg_set_format_d10f8313ae63295e: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_dfe6d4eb5f151ec5: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_fragment_1e4dc371430f66f1: function(arg0, arg1) {
            arg0.fragment = arg1;
        },
        __wbg_set_front_face_22be217f07790f73: function(arg0, arg1) {
            arg0.frontFace = __wbindgen_enum_GpuFrontFace[arg1];
        },
        __wbg_set_g_aacf698d1f456fbb: function(arg0, arg1) {
            arg0.g = arg1;
        },
        __wbg_set_has_dynamic_offset_618b67d603687f03: function(arg0, arg1) {
            arg0.hasDynamicOffset = arg1 !== 0;
        },
        __wbg_set_height_403ab6eba9e57b09: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_height_44952097d31bed89: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_height_509d9e3b7e8d4196: function(arg0, arg1) {
            arg0.height = arg1 >>> 0;
        },
        __wbg_set_label_1ee82f6627be28c2: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_20bc0f80ab8e975b: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_3fa21e6201fe239c: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_59dbf5ba985263a7: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_88f7cdd319477934: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_9bfc37a9397cbf44: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_acbeddb885055814: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_ad273bacb4b6c425: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_b401722ab19aeb4a: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_ce7964552e7f52f8: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_d4996682843de0c5: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_dd0f0463550acb2c: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_ee93b4078a2d5766: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_f5c7ddf70619c505: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_layout_75977fd66c86bbab: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_b45a25a2ea6b1969: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_gpu_auto_layout_mode_cbcc660a7dc40bb9: function(arg0, arg1) {
            arg0.layout = __wbindgen_enum_GpuAutoLayoutMode[arg1];
        },
        __wbg_set_load_op_f4bc7b1379a06c80: function(arg0, arg1) {
            arg0.loadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_lod_max_clamp_3975228f426a8e9b: function(arg0, arg1) {
            arg0.lodMaxClamp = arg1;
        },
        __wbg_set_lod_min_clamp_8980ac1d8f1d1ed8: function(arg0, arg1) {
            arg0.lodMinClamp = arg1;
        },
        __wbg_set_mag_filter_fe39f9238b1f289e: function(arg0, arg1) {
            arg0.magFilter = __wbindgen_enum_GpuFilterMode[arg1];
        },
        __wbg_set_mapped_at_creation_a670e5aee8f0ad0c: function(arg0, arg1) {
            arg0.mappedAtCreation = arg1 !== 0;
        },
        __wbg_set_mask_caaaba2f19c4c156: function(arg0, arg1) {
            arg0.mask = arg1 >>> 0;
        },
        __wbg_set_max_anisotropy_fb3d82e80cc89486: function(arg0, arg1) {
            arg0.maxAnisotropy = arg1;
        },
        __wbg_set_min_binding_size_f64_8e5aca9b2697483b: function(arg0, arg1) {
            arg0.minBindingSize = arg1;
        },
        __wbg_set_min_filter_5ab1954af7616115: function(arg0, arg1) {
            arg0.minFilter = __wbindgen_enum_GpuFilterMode[arg1];
        },
        __wbg_set_mip_level_6befb3ec6d18f1ba: function(arg0, arg1) {
            arg0.mipLevel = arg1 >>> 0;
        },
        __wbg_set_mip_level_count_1f5cc4c8588597bc: function(arg0, arg1) {
            arg0.mipLevelCount = arg1 >>> 0;
        },
        __wbg_set_mip_level_count_b019ad4e9a78c28e: function(arg0, arg1) {
            arg0.mipLevelCount = arg1 >>> 0;
        },
        __wbg_set_mipmap_filter_47bf855576ada903: function(arg0, arg1) {
            arg0.mipmapFilter = __wbindgen_enum_GpuMipmapFilterMode[arg1];
        },
        __wbg_set_mode_c5394094b4dd6f52: function(arg0, arg1) {
            arg0.mode = __wbindgen_enum_GpuCanvasToneMappingMode[arg1];
        },
        __wbg_set_module_a041e09949766c12: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_module_fda1d13fb7ecfd39: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_multisample_f4b28aa72ef24967: function(arg0, arg1) {
            arg0.multisample = arg1;
        },
        __wbg_set_multisampled_572f848600b65a41: function(arg0, arg1) {
            arg0.multisampled = arg1 !== 0;
        },
        __wbg_set_nodeValue_346db2c9bfbfaa83: function(arg0, arg1, arg2) {
            arg0.nodeValue = arg1 === 0 ? undefined : getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_offset_f64_564fdd6ca9b91305: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_f64_89080ff6d02e9783: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_f64_94fbfe96d8c91235: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_offset_f64_ecd977c03a47a1d1: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_operation_eaa4951aa4e934fa: function(arg0, arg1) {
            arg0.operation = __wbindgen_enum_GpuBlendOperation[arg1];
        },
        __wbg_set_origin_gpu_origin_3d_dict_5593e12db3478607: function(arg0, arg1) {
            arg0.origin = arg1;
        },
        __wbg_set_pass_op_aa7be94decc3871f: function(arg0, arg1) {
            arg0.passOp = __wbindgen_enum_GpuStencilOperation[arg1];
        },
        __wbg_set_power_preference_42fae042cd45c595: function(arg0, arg1) {
            arg0.powerPreference = __wbindgen_enum_GpuPowerPreference[arg1];
        },
        __wbg_set_primitive_e9a4c1872f7eca9b: function(arg0, arg1) {
            arg0.primitive = arg1;
        },
        __wbg_set_query_set_e7f414b57cfb5932: function(arg0, arg1) {
            arg0.querySet = arg1;
        },
        __wbg_set_r_c5dbd37e9b357685: function(arg0, arg1) {
            arg0.r = arg1;
        },
        __wbg_set_required_features_a78178f652f98677: function(arg0, arg1, arg2) {
            arg0.requiredFeatures = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_required_limits_ba1a8d2ba0d39bf4: function(arg0, arg1) {
            arg0.requiredLimits = arg1;
        },
        __wbg_set_resolve_target_gpu_texture_view_788dbeeb179e3819: function(arg0, arg1) {
            arg0.resolveTarget = arg1;
        },
        __wbg_set_resource_25099cd2650edba7: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_buffer_binding_d48f14a6054dd7ed: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_external_texture_b8008dc3f35b8c6c: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_texture_view_a9de2f32d1617f12: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_rows_per_image_1a96cb9dabb65797: function(arg0, arg1) {
            arg0.rowsPerImage = arg1 >>> 0;
        },
        __wbg_set_rows_per_image_77b4c7a8531a603e: function(arg0, arg1) {
            arg0.rowsPerImage = arg1 >>> 0;
        },
        __wbg_set_sample_count_bdbdfd332a44bae3: function(arg0, arg1) {
            arg0.sampleCount = arg1 >>> 0;
        },
        __wbg_set_sample_type_e28af22061e5c9db: function(arg0, arg1) {
            arg0.sampleType = __wbindgen_enum_GpuTextureSampleType[arg1];
        },
        __wbg_set_sampler_cb28f1ec909ab870: function(arg0, arg1) {
            arg0.sampler = arg1;
        },
        __wbg_set_shader_location_1e7f05068ebcf852: function(arg0, arg1) {
            arg0.shaderLocation = arg1 >>> 0;
        },
        __wbg_set_size_f64_441b7baae264056d: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_f64_911f96b091968bd1: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_gpu_extent_3d_dict_8ccece92974ff3a4: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_src_factor_103c0fe3b1081841: function(arg0, arg1) {
            arg0.srcFactor = __wbindgen_enum_GpuBlendFactor[arg1];
        },
        __wbg_set_stencil_back_b23c38607c2e71bf: function(arg0, arg1) {
            arg0.stencilBack = arg1;
        },
        __wbg_set_stencil_clear_value_2b985a0b7c3564af: function(arg0, arg1) {
            arg0.stencilClearValue = arg1 >>> 0;
        },
        __wbg_set_stencil_front_511cd11b700e64ff: function(arg0, arg1) {
            arg0.stencilFront = arg1;
        },
        __wbg_set_stencil_load_op_868ea4bf013ffe03: function(arg0, arg1) {
            arg0.stencilLoadOp = __wbindgen_enum_GpuLoadOp[arg1];
        },
        __wbg_set_stencil_read_mask_2bccc3032a6cb94e: function(arg0, arg1) {
            arg0.stencilReadMask = arg1 >>> 0;
        },
        __wbg_set_stencil_read_only_cbc478eb24700132: function(arg0, arg1) {
            arg0.stencilReadOnly = arg1 !== 0;
        },
        __wbg_set_stencil_store_op_7df6b72bcc49821f: function(arg0, arg1) {
            arg0.stencilStoreOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_stencil_write_mask_77d12d8d1ed99678: function(arg0, arg1) {
            arg0.stencilWriteMask = arg1 >>> 0;
        },
        __wbg_set_step_mode_5e31407982878607: function(arg0, arg1) {
            arg0.stepMode = __wbindgen_enum_GpuVertexStepMode[arg1];
        },
        __wbg_set_storage_texture_76d237e0e436a1ae: function(arg0, arg1) {
            arg0.storageTexture = arg1;
        },
        __wbg_set_store_op_07f418f2845874bf: function(arg0, arg1) {
            arg0.storeOp = __wbindgen_enum_GpuStoreOp[arg1];
        },
        __wbg_set_strip_index_format_eaee412cda30b82a: function(arg0, arg1) {
            arg0.stripIndexFormat = __wbindgen_enum_GpuIndexFormat[arg1];
        },
        __wbg_set_swizzle_45843256e6043583: function(arg0, arg1, arg2) {
            arg0.swizzle = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_targets_fabcfadfa1f289b0: function(arg0, arg1, arg2) {
            arg0.targets = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_textContent_b11854f3557883d6: function(arg0, arg1, arg2) {
            arg0.textContent = arg1 === 0 ? undefined : getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_texture_5c97f27acb6e2915: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_texture_c59efd1ec36ea41e: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_timeout_3bdd2531a873744a: function(arg0, arg1) {
            arg0.timeout = arg1 >>> 0;
        },
        __wbg_set_timestamp_writes_2227638ddfdfb3c1: function(arg0, arg1) {
            arg0.timestampWrites = arg1;
        },
        __wbg_set_tone_mapping_3ccc8aeefd81b45d: function(arg0, arg1) {
            arg0.toneMapping = arg1;
        },
        __wbg_set_topology_483699b88f7c3411: function(arg0, arg1) {
            arg0.topology = __wbindgen_enum_GpuPrimitiveTopology[arg1];
        },
        __wbg_set_type_0447ddbeea0ccdc4: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuSamplerBindingType[arg1];
        },
        __wbg_set_type_551d70663fbf6c0e: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuBufferBindingType[arg1];
        },
        __wbg_set_type_e11cba1c01ce280d: function(arg0, arg1, arg2) {
            arg0.type = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_unclipped_depth_3a503eca022e0271: function(arg0, arg1) {
            arg0.unclippedDepth = arg1 !== 0;
        },
        __wbg_set_usage_4c148213a222a823: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_4cef7a10766d7969: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_5598c8ac26357594: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_usage_dacda442e3a0bad2: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_value_59a65e35c3e306b0: function(arg0, arg1, arg2) {
            arg0.value = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_value_e0911ea3daf022eb: function(arg0, arg1, arg2) {
            arg0.value = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_vertex_8ebfcb7d667b1dbe: function(arg0, arg1) {
            arg0.vertex = arg1;
        },
        __wbg_set_view_dimension_4069fd6f4683509d: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_dimension_45d00cec3b9d2a7d: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_formats_365c62f710ee1a54: function(arg0, arg1, arg2) {
            arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_view_formats_e8b5eeb06345cb2a: function(arg0, arg1, arg2) {
            arg0.viewFormats = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_view_gpu_texture_view_f9eaaff361b16fe1: function(arg0, arg1) {
            arg0.view = arg1;
        },
        __wbg_set_view_gpu_texture_view_ff24a84e6eeaa0a6: function(arg0, arg1) {
            arg0.view = arg1;
        },
        __wbg_set_visibility_5b9cca0eb2a2b086: function(arg0, arg1) {
            arg0.visibility = arg1 >>> 0;
        },
        __wbg_set_width_70125204d7bba716: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_width_7c7831fbabccf867: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_width_ecaf4b9e96183749: function(arg0, arg1) {
            arg0.width = arg1 >>> 0;
        },
        __wbg_set_write_mask_450ca7a8154dee5d: function(arg0, arg1) {
            arg0.writeMask = arg1 >>> 0;
        },
        __wbg_set_x_86ce1dad73574e0a: function(arg0, arg1) {
            arg0.x = arg1 >>> 0;
        },
        __wbg_set_y_649eb7ac797bef0f: function(arg0, arg1) {
            arg0.y = arg1 >>> 0;
        },
        __wbg_set_z_3bbce79c88dfbad8: function(arg0, arg1) {
            arg0.z = arg1 >>> 0;
        },
        __wbg_shaderSource_c022bd58fe9e4a53: function(arg0, arg1, arg2, arg3) {
            arg0.shaderSource(arg1, getStringFromWasm0(arg2, arg3));
        },
        __wbg_shaderSource_cca1415f8f306ea0: function(arg0, arg1, arg2, arg3) {
            arg0.shaderSource(arg1, getStringFromWasm0(arg2, arg3));
        },
        __wbg_shiftKey_097a44ca79fbb09c: function(arg0) {
            const ret = arg0.shiftKey;
            return ret;
        },
        __wbg_shiftKey_9b141ba8615d9373: function(arg0) {
            const ret = arg0.shiftKey;
            return ret;
        },
        __wbg_showStartupError_9650f609ef7ebe5f: function(arg0, arg1, arg2, arg3, arg4) {
            const ret = showStartupError(arg0, getStringFromWasm0(arg1, arg2), arg3, arg4);
            return ret;
        },
        __wbg_size_62142edfe2542cc3: function(arg0) {
            const ret = arg0.size;
            return ret;
        },
        __wbg_stack_575c4e0918581b9c: function(arg0, arg1) {
            const ret = arg1.stack;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_state_b885641743e23797: function() { return handleError(function (arg0) {
            const ret = arg0.state;
            return ret;
        }, arguments); },
        __wbg_static_accessor_GLOBAL_5b59c807dad946c8: function() {
            const ret = typeof global === 'undefined' ? undefined : global;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_GLOBAL_THIS_50347cf7bb427660: function() {
            const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_SELF_88fdba72e177fcf4: function() {
            const ret = typeof self === 'undefined' ? undefined : self;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_WINDOW_7cd050778d82f47e: function() {
            const ret = typeof window === 'undefined' ? undefined : window;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_stencilFuncSeparate_bb84ece7e3b3973c: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3, arg4 >>> 0);
        },
        __wbg_stencilFuncSeparate_bd27387b43898bcc: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilFuncSeparate(arg1 >>> 0, arg2 >>> 0, arg3, arg4 >>> 0);
        },
        __wbg_stencilMaskSeparate_077959bf7386f386: function(arg0, arg1, arg2) {
            arg0.stencilMaskSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_stencilMaskSeparate_bdf4cda3664cdc96: function(arg0, arg1, arg2) {
            arg0.stencilMaskSeparate(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_stencilMask_d8f6bd8e1b55318f: function(arg0, arg1) {
            arg0.stencilMask(arg1 >>> 0);
        },
        __wbg_stencilMask_f37e042ec5153e86: function(arg0, arg1) {
            arg0.stencilMask(arg1 >>> 0);
        },
        __wbg_stencilOpSeparate_1a6b75db60124110: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilOpSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_stencilOpSeparate_c6a8b7ce8bb18b20: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.stencilOpSeparate(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0, arg4 >>> 0);
        },
        __wbg_stopPropagation_7a657081f3a7afa9: function(arg0) {
            arg0.stopPropagation();
        },
        __wbg_style_847235b933a84fcb: function(arg0) {
            const ret = arg0.style;
            return ret;
        },
        __wbg_subgroupMaxSize_09b883c0236a5c6d: function(arg0) {
            const ret = arg0.subgroupMaxSize;
            return ret;
        },
        __wbg_subgroupMinSize_155c85977fb6067b: function(arg0) {
            const ret = arg0.subgroupMinSize;
            return ret;
        },
        __wbg_submit_e0dd98a470b1b0f8: function(arg0, arg1, arg2) {
            arg0.submit(getArrayJsValueViewFromWasm0(arg1, arg2));
        },
        __wbg_tagName_254043c3b5410e9c: function(arg0, arg1) {
            const ret = arg1.tagName;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_target_433ee26da44f4cd2: function(arg0) {
            const ret = arg0.target;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_terminate_21f3a040a2494e15: function(arg0) {
            arg0.terminate();
        },
        __wbg_texImage2D_74ae306252aab3cb: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texImage2D_9422527c5f33530c: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texImage2D_d5685c4ef05efc2d: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texImage3D_579a4179accae2fc: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.texImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8 >>> 0, arg9 >>> 0, arg10);
        }, arguments); },
        __wbg_texImage3D_57eb90a7de74e989: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10) {
            arg0.texImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8 >>> 0, arg9 >>> 0, arg10);
        }, arguments); },
        __wbg_texParameteri_18d42f7a3d861670: function(arg0, arg1, arg2, arg3) {
            arg0.texParameteri(arg1 >>> 0, arg2 >>> 0, arg3);
        },
        __wbg_texParameteri_bd714bc882f610bd: function(arg0, arg1, arg2, arg3) {
            arg0.texParameteri(arg1 >>> 0, arg2 >>> 0, arg3);
        },
        __wbg_texStorage2D_f7e9f00516277dfb: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.texStorage2D(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_texStorage3D_9cb99255b71dda44: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.texStorage3D(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5, arg6);
        },
        __wbg_texSubImage2D_1a1b2d72de5bb0a0: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_6cc165906f01db52: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_725f10cb94bd6df7: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_74a9e0cb2a870f36: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_7669569318063c4a: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_ea568aedec020967: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_f42e4a97bb6987ce: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_f7d3f6f62e242a29: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage2D_fd37a26cbfb4219b: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9) {
            arg0.texSubImage2D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7 >>> 0, arg8 >>> 0, arg9);
        }, arguments); },
        __wbg_texSubImage3D_11e533fc7f47c55e: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_32b1a43c3135828e: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_37f07ed14486e8b9: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_4b447be4b6a69fa4: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_851b5d842c32d7ff: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_be788b6195ca6423: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_c16d7658f88c8c95: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_texSubImage3D_d4aa011a5182b43d: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11) {
            arg0.texSubImage3D(arg1 >>> 0, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9 >>> 0, arg10 >>> 0, arg11);
        }, arguments); },
        __wbg_text_ee8f1d00656cf7ba: function(arg0) {
            const ret = arg0.text();
            return ret;
        },
        __wbg_then_3835aac17d29bf59: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_then_50c4cf7c4d3bbb80: function(arg0, arg1, arg2) {
            const ret = arg0.then(arg1, arg2);
            return ret;
        },
        __wbg_then_e2c8d38f1d0ac48e: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_timeRemaining_eebb1528e88b792f: function(arg0) {
            const ret = arg0.timeRemaining();
            return ret;
        },
        __wbg_timeStamp_84047556dd7b5fe7: function(arg0) {
            const ret = arg0.timeStamp;
            return ret;
        },
        __wbg_toDataURL_8832ee97cf9266b4: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            const ret = arg1.toDataURL(getStringFromWasm0(arg2, arg3));
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_top_30d1c216e846c066: function(arg0) {
            const ret = arg0.top;
            return ret;
        },
        __wbg_type_265eb8885c4a106d: function(arg0, arg1) {
            const ret = arg1.type;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_types_26d4b2484affe11e: function(arg0) {
            const ret = arg0.types;
            return ret;
        },
        __wbg_unconfigure_f3d8d93c8c5ed0bf: function(arg0) {
            arg0.unconfigure();
        },
        __wbg_uniform1f_818a0bc19210ac99: function(arg0, arg1, arg2) {
            arg0.uniform1f(arg1, arg2);
        },
        __wbg_uniform1f_ab3cb4f147ca90e9: function(arg0, arg1, arg2) {
            arg0.uniform1f(arg1, arg2);
        },
        __wbg_uniform1i_a7a2db6fcaf4dbca: function(arg0, arg1, arg2) {
            arg0.uniform1i(arg1, arg2);
        },
        __wbg_uniform1i_e391d5033884c865: function(arg0, arg1, arg2) {
            arg0.uniform1i(arg1, arg2);
        },
        __wbg_uniform1ui_638197e4148c578b: function(arg0, arg1, arg2) {
            arg0.uniform1ui(arg1, arg2 >>> 0);
        },
        __wbg_uniform2fv_35c5ab7858251d76: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2fv_53a8207d2f37fe46: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2iv_79bcbda64191fa4d: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2iv_82d2d9938a8cdd3f: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform2uiv_74089ba0653ad1dc: function(arg0, arg1, arg2, arg3) {
            arg0.uniform2uiv(arg1, getArrayU32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3fv_7ffd82225f7386cf: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3fv_9ea2e2aab92786ab: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3iv_1a5d587a3dab8353: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3iv_5f376cb2fcc5e8a9: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform3uiv_8c53a562bf8b1b23: function(arg0, arg1, arg2, arg3) {
            arg0.uniform3uiv(arg1, getArrayU32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4f_3f7685f8d5323bbd: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.uniform4f(arg1, arg2, arg3, arg4, arg5);
        },
        __wbg_uniform4f_6f39898bf460f232: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.uniform4f(arg1, arg2, arg3, arg4, arg5);
        },
        __wbg_uniform4fv_3d44b8a202950f0f: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4fv_902814d2bb0297e6: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4fv(arg1, getArrayF32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4iv_4620d5ec814c718e: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4iv_59192b3e3b04bb43: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4iv(arg1, getArrayI32FromWasm0(arg2, arg3));
        },
        __wbg_uniform4uiv_096a27a275c80a98: function(arg0, arg1, arg2, arg3) {
            arg0.uniform4uiv(arg1, getArrayU32FromWasm0(arg2, arg3));
        },
        __wbg_uniformBlockBinding_c07352e62ab28751: function(arg0, arg1, arg2, arg3) {
            arg0.uniformBlockBinding(arg1, arg2 >>> 0, arg3 >>> 0);
        },
        __wbg_uniformMatrix2fv_9cb564b0b3e3ee59: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix2fv_a56d97c08d5caca4: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix2x3fv_3de3a19f25337330: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2x3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix2x4fv_1b36a8fb1559da83: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix2x4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3fv_41b692f57851c624: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3fv_a9dd4c176a199df5: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3x2fv_2db1c793506c86a0: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3x2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix3x4fv_c98919bc0870c7ca: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix3x4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4fv_e13d6aa176330460: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4fv_e92521a98ad6eda6: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4x2fv_419640b1eb20bcbb: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4x2fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_uniformMatrix4x3fv_03b1aba96a9fd243: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.uniformMatrix4x3fv(arg1, arg2 !== 0, getArrayF32FromWasm0(arg3, arg4));
        },
        __wbg_unmap_19bff12506c98711: function(arg0) {
            arg0.unmap();
        },
        __wbg_useProgram_dc2cd4f3e981b320: function(arg0, arg1) {
            arg0.useProgram(arg1);
        },
        __wbg_useProgram_fa367872aedba171: function(arg0, arg1) {
            arg0.useProgram(arg1);
        },
        __wbg_userAgent_0ff467f5dc65606a: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.userAgent;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_userAgent_7c3cf973eb8c879a: function() { return handleError(function (arg0, arg1) {
            const ret = arg1.userAgent;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        }, arguments); },
        __wbg_valueOf_1c242391ca4e0d7a: function(arg0) {
            const ret = arg0.valueOf();
            return ret;
        },
        __wbg_value_6a8c75e3417f13c9: function(arg0, arg1) {
            const ret = arg1.value;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_value_fad77207e2023680: function(arg0, arg1) {
            const ret = arg1.value;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_vendor_a0fe9f825c0cd298: function(arg0, arg1) {
            const ret = arg1.vendor;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_vertexAttribDivisorANGLE_4cb7735b60926674: function(arg0, arg1, arg2) {
            arg0.vertexAttribDivisorANGLE(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_vertexAttribDivisor_bf540c41e2fb6182: function(arg0, arg1, arg2) {
            arg0.vertexAttribDivisor(arg1 >>> 0, arg2 >>> 0);
        },
        __wbg_vertexAttribIPointer_9bf1c4120e520dad: function(arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.vertexAttribIPointer(arg1 >>> 0, arg2, arg3 >>> 0, arg4, arg5);
        },
        __wbg_vertexAttribPointer_259dc89999825634: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.vertexAttribPointer(arg1 >>> 0, arg2, arg3 >>> 0, arg4 !== 0, arg5, arg6);
        },
        __wbg_vertexAttribPointer_5d0ba29af798f64f: function(arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.vertexAttribPointer(arg1 >>> 0, arg2, arg3 >>> 0, arg4 !== 0, arg5, arg6);
        },
        __wbg_viewport_b61b9a7483d8b6e8: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.viewport(arg1, arg2, arg3, arg4);
        },
        __wbg_viewport_ecbea0c22578981d: function(arg0, arg1, arg2, arg3, arg4) {
            arg0.viewport(arg1, arg2, arg3, arg4);
        },
        __wbg_warn_0bd2ee923e758cf7: function(arg0) {
            console.warn(arg0);
        },
        __wbg_width_7fb9e560b547a36a: function(arg0) {
            const ret = arg0.width;
            return ret;
        },
        __wbg_width_d2e01df76e205382: function(arg0) {
            const ret = arg0.width;
            return ret;
        },
        __wbg_width_f01d7ebe359b0aab: function(arg0) {
            const ret = arg0.width;
            return ret;
        },
        __wbg_writeBuffer_ed8d6debb173002d: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.writeBuffer(arg1, arg2, getArrayU8FromWasm0(arg3, arg4), arg5, arg6);
        }, arguments); },
        __wbg_writeText_89fc3084a5db4094: function(arg0, arg1, arg2) {
            const ret = arg0.writeText(getStringFromWasm0(arg1, arg2));
            return ret;
        },
        __wbg_writeTexture_1142683d0b7f7ca4: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.writeTexture(arg1, getArrayU8FromWasm0(arg2, arg3), arg4, arg5);
        }, arguments); },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 5916, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("Array<any>"), Externref], shim_idx: 837, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___js_sys_b50a7426fd1122ac___Array__wasm_bindgen_1e77a9456c7d899d___JsValue______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("ClipboardEvent")], shim_idx: 836, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_ClipboardEvent__ClipboardEvent______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000004: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("CompositionEvent")], shim_idx: 834, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000005: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("DragEvent")], shim_idx: 833, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000006: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("Event")], shim_idx: 835, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_IdleDeadline__IdleDeadline______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000007: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDevice")], shim_idx: 4149, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000008: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDeviceLostInfo")], shim_idx: 4150, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000009: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPURenderPipeline")], shim_idx: 4151, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuRenderPipeline__GpuRenderPipeline__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_);
            return ret;
        },
        __wbindgen_generic_000000000000000a: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUUncapturedErrorEvent")], shim_idx: 4152, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuUncapturedErrorEvent__GpuUncapturedErrorEvent______true_);
            return ret;
        },
        __wbindgen_generic_000000000000000b: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("IdleDeadline")], shim_idx: 835, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_IdleDeadline__IdleDeadline______true__12);
            return ret;
        },
        __wbindgen_generic_000000000000000c: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("KeyboardEvent")], shim_idx: 834, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true__13);
            return ret;
        },
        __wbindgen_generic_000000000000000d: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("MediaQueryListEvent")], shim_idx: 836, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_ClipboardEvent__ClipboardEvent______true__14);
            return ret;
        },
        __wbindgen_generic_000000000000000e: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("MouseEvent")], shim_idx: 834, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true__15);
            return ret;
        },
        __wbindgen_generic_000000000000000f: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("PointerEvent")], shim_idx: 833, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true__16);
            return ret;
        },
        __wbindgen_generic_0000000000000010: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("WheelEvent")], shim_idx: 833, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true__17);
            return ret;
        },
        __wbindgen_generic_0000000000000011: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("any")], shim_idx: 4148, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___sys__JsNullable_wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000012: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("undefined")], shim_idx: 4148, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___sys__JsNullable_wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true__19);
            return ret;
        },
        __wbindgen_generic_0000000000000013: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [], shim_idx: 1332, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke_______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000014: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [], shim_idx: 5735, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke_______true__1_);
            return ret;
        },
        __wbindgen_generic_0000000000000015: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000016: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(F32)) -> NamedExternref("Float32Array")`.
            const ret = getArrayF32FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000017: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(I16)) -> NamedExternref("Int16Array")`.
            const ret = getArrayI16FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000018: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(I32)) -> NamedExternref("Int32Array")`.
            const ret = getArrayI32FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_0000000000000019: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(I8)) -> NamedExternref("Int8Array")`.
            const ret = getArrayI8FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000001a: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U16)) -> NamedExternref("Uint16Array")`.
            const ret = getArrayU16FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000001b: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U32)) -> NamedExternref("Uint32Array")`.
            const ret = getArrayU32FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000001c: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U8)) -> NamedExternref("Uint8Array")`.
            const ret = getArrayU8FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000001d: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./portfolio_bg.js": import0,
        "./snippets/portfolio-203d886f7e14a27a/inline0.js": import1,
        "./snippets/portfolio-203d886f7e14a27a/inline0.js": import2,
        "./snippets/cranpose-b0125bc958b5447d/inline3.js": import3,
        "./snippets/cranpose-b0125bc958b5447d/inline0.js": import4,
        "./snippets/cranpose-b0125bc958b5447d/inline0.js": import5,
        "./snippets/cranpose-b0125bc958b5447d/inline3.js": import6,
        "./snippets/cranpose-b0125bc958b5447d/inline2.js": import7,
        "./snippets/cranpose-b0125bc958b5447d/inline1.js": import8,
        "./snippets/cranpose-b0125bc958b5447d/inline0.js": import9,
        "./snippets/cranpose-b0125bc958b5447d/inline0.js": import10,
        "./snippets/cranpose-b0125bc958b5447d/inline0.js": import11,
        "./snippets/cranpose-b0125bc958b5447d/inline1.js": import12,
        "./snippets/cranpose-b0125bc958b5447d/inline2.js": import13,
        "./snippets/cranpose-b0125bc958b5447d/inline3.js": import14,
        "./snippets/cranpose-b0125bc958b5447d/inline3.js": import15,
        "./snippets/cranpose-b0125bc958b5447d/inline3.js": import16,
    };
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke_______true_(arg0, arg1) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke_______true_(arg0, arg1);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke_______true__1_(arg0, arg1) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke_______true__1_(arg0, arg1);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_ClipboardEvent__ClipboardEvent______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_ClipboardEvent__ClipboardEvent______true_(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true_(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true_(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_IdleDeadline__IdleDeadline______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_IdleDeadline__IdleDeadline______true_(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuUncapturedErrorEvent__GpuUncapturedErrorEvent______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuUncapturedErrorEvent__GpuUncapturedErrorEvent______true_(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_IdleDeadline__IdleDeadline______true__12(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_IdleDeadline__IdleDeadline______true__12(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true__13(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true__13(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_ClipboardEvent__ClipboardEvent______true__14(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_ClipboardEvent__ClipboardEvent______true__14(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true__15(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_MouseEvent__MouseEvent______true__15(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true__16(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true__16(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true__17(arg0, arg1, arg2) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___web_sys_4e304fe48a7320e6___features__gen_DragEvent__DragEvent______true__17(arg0, arg1, arg2);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuDevice__GpuDevice__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuRenderPipeline__GpuRenderPipeline__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuRenderPipeline__GpuRenderPipeline__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___sys__JsNullable_wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___sys__JsNullable_wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___sys__JsNullable_wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true__19(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___wasm_bindgen_1e77a9456c7d899d___sys__JsNullable_wgpu_97ea388c663a6d64___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_1e77a9456c7d899d___JsError___true__19(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___js_sys_b50a7426fd1122ac___Function_fn_wasm_bindgen_1e77a9456c7d899d___JsValue_____wasm_bindgen_1e77a9456c7d899d___sys__Undefined___js_sys_b50a7426fd1122ac___Function_fn_wasm_bindgen_1e77a9456c7d899d___JsValue_____wasm_bindgen_1e77a9456c7d899d___sys__Undefined_______true_(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___js_sys_b50a7426fd1122ac___Function_fn_wasm_bindgen_1e77a9456c7d899d___JsValue_____wasm_bindgen_1e77a9456c7d899d___sys__Undefined___js_sys_b50a7426fd1122ac___Function_fn_wasm_bindgen_1e77a9456c7d899d___JsValue_____wasm_bindgen_1e77a9456c7d899d___sys__Undefined_______true_(arg0, arg1, arg2, arg3);
}

function wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___js_sys_b50a7426fd1122ac___Array__wasm_bindgen_1e77a9456c7d899d___JsValue______true_(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_1e77a9456c7d899d___convert__closures_____invoke___js_sys_b50a7426fd1122ac___Array__wasm_bindgen_1e77a9456c7d899d___JsValue______true_(arg0, arg1, arg2, arg3);
}


const __wbindgen_enum_GpuAddressMode = ["clamp-to-edge", "repeat", "mirror-repeat"];


const __wbindgen_enum_GpuAutoLayoutMode = ["auto"];


const __wbindgen_enum_GpuBlendFactor = ["zero", "one", "src", "one-minus-src", "src-alpha", "one-minus-src-alpha", "dst", "one-minus-dst", "dst-alpha", "one-minus-dst-alpha", "src-alpha-saturated", "constant", "one-minus-constant", "src1", "one-minus-src1", "src1-alpha", "one-minus-src1-alpha"];


const __wbindgen_enum_GpuBlendOperation = ["add", "subtract", "reverse-subtract", "min", "max"];


const __wbindgen_enum_GpuBufferBindingType = ["uniform", "storage", "read-only-storage"];


const __wbindgen_enum_GpuCanvasAlphaMode = ["opaque", "premultiplied"];


const __wbindgen_enum_GpuCanvasToneMappingMode = ["standard", "extended"];


const __wbindgen_enum_GpuCompareFunction = ["never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"];


const __wbindgen_enum_GpuCullMode = ["none", "front", "back"];


const __wbindgen_enum_GpuDeviceLostReason = ["unknown", "destroyed"];


const __wbindgen_enum_GpuErrorFilter = ["validation", "out-of-memory", "internal"];


const __wbindgen_enum_GpuFilterMode = ["nearest", "linear"];


const __wbindgen_enum_GpuFrontFace = ["ccw", "cw"];


const __wbindgen_enum_GpuIndexFormat = ["uint16", "uint32"];


const __wbindgen_enum_GpuLoadOp = ["load", "clear"];


const __wbindgen_enum_GpuMipmapFilterMode = ["nearest", "linear"];


const __wbindgen_enum_GpuPowerPreference = ["low-power", "high-performance"];


const __wbindgen_enum_GpuPrimitiveTopology = ["point-list", "line-list", "line-strip", "triangle-list", "triangle-strip"];


const __wbindgen_enum_GpuSamplerBindingType = ["filtering", "non-filtering", "comparison"];


const __wbindgen_enum_GpuStencilOperation = ["keep", "zero", "replace", "invert", "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap"];


const __wbindgen_enum_GpuStorageTextureAccess = ["write-only", "read-only", "read-write"];


const __wbindgen_enum_GpuStoreOp = ["store", "discard"];


const __wbindgen_enum_GpuTextureAspect = ["all", "stencil-only", "depth-only"];


const __wbindgen_enum_GpuTextureDimension = ["1d", "2d", "3d"];


const __wbindgen_enum_GpuTextureFormat = ["r8unorm", "r8snorm", "r8uint", "r8sint", "r16unorm", "r16snorm", "r16uint", "r16sint", "r16float", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r32uint", "r32sint", "r32float", "rg16unorm", "rg16snorm", "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "rg32uint", "rg32sint", "rg32float", "rgba16unorm", "rgba16snorm", "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float", "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float", "depth32float-stencil8", "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb", "bc3-rgba-unorm", "bc3-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm", "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm", "bc7-rgba-unorm-srgb", "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb", "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm", "eac-rg11unorm", "eac-rg11snorm", "astc-4x4-unorm", "astc-4x4-unorm-srgb", "astc-5x4-unorm", "astc-5x4-unorm-srgb", "astc-5x5-unorm", "astc-5x5-unorm-srgb", "astc-6x5-unorm", "astc-6x5-unorm-srgb", "astc-6x6-unorm", "astc-6x6-unorm-srgb", "astc-8x5-unorm", "astc-8x5-unorm-srgb", "astc-8x6-unorm", "astc-8x6-unorm-srgb", "astc-8x8-unorm", "astc-8x8-unorm-srgb", "astc-10x5-unorm", "astc-10x5-unorm-srgb", "astc-10x6-unorm", "astc-10x6-unorm-srgb", "astc-10x8-unorm", "astc-10x8-unorm-srgb", "astc-10x10-unorm", "astc-10x10-unorm-srgb", "astc-12x10-unorm", "astc-12x10-unorm-srgb", "astc-12x12-unorm", "astc-12x12-unorm-srgb"];


const __wbindgen_enum_GpuTextureSampleType = ["float", "unfilterable-float", "depth", "sint", "uint"];


const __wbindgen_enum_GpuTextureViewDimension = ["1d", "2d", "2d-array", "cube", "cube-array", "3d"];


const __wbindgen_enum_GpuVertexFormat = ["uint8", "uint8x2", "uint8x4", "sint8", "sint8x2", "sint8x4", "unorm8", "unorm8x2", "unorm8x4", "snorm8", "snorm8x2", "snorm8x4", "uint16", "uint16x2", "uint16x4", "sint16", "sint16x2", "sint16x4", "unorm16", "unorm16x2", "unorm16x4", "snorm16", "snorm16x2", "snorm16x4", "float16", "float16x2", "float16x4", "float32", "float32x2", "float32x3", "float32x4", "uint32", "uint32x2", "uint32x3", "uint32x4", "sint32", "sint32x2", "sint32x3", "sint32x4", "unorm10-10-10-2", "unorm8x4-bgra"];


const __wbindgen_enum_GpuVertexStepMode = ["vertex", "instance"];

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(state => wasm.__wbindgen_destroy_closure(state.a, state.b));

function debugString(val) {
    switch (typeof val) {
        // primitive types
        case 'number':
        case 'boolean':
        case 'undefined':
        return `${val}`;
        case 'string':
        return JSON.stringify(val);
        case 'bigint':
        return `${val}n`;
        case 'symbol':
        return val.description !== undefined
            ? `Symbol(${val.description})`
            : 'Symbol';
        case 'function':
        return typeof val.name === 'string' && val.name !== ''
            ? `Function(${val.name})`
            : 'Function';
        case 'object': {
            if (val === null) {
                return 'null';
            }
            // objects
            if (Array.isArray(val)) {
                return '[' + Array.from(val, debugString).join(', ') + ']';
            }
            // errors
            if (val instanceof Error) {
                return `${val.name}: ${val.message}\n${val.stack}`;
            }

            const toStringOutput = toString.call(val);
            // Test for built-in
            const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

            // Failed to match the standard '[object ClassName]'
            if (className === undefined) {
                return toStringOutput;
            }
            if (className === 'Object') {
                // we're a user defined class or Object
                // JSON.stringify avoids problems with cycles, and is generally much
                // easier than looping through ownProperties of `val`.
                try {
                    return 'Object(' + JSON.stringify(val) + ')';
                } catch (_) {
                    return 'Object';
                }
            }
            // TODO we could test for more things here, like `Set`s and `Map`s.
            return className;
        }
        // Per MDN: 'This list of values is exhaustive.'
        // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayI16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
}

function getArrayI32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayI8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

function getArrayJsValueViewFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    const mem = getDataViewMemory0();
    const result = [];
    for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
    }
    return result;
}

function getArrayU16FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint16ArrayMemory0().subarray(ptr / 2, ptr / 2 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

function getClampedArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ClampedArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedInt16ArrayMemory0 = null;
function getInt16ArrayMemory0() {
    if (cachedInt16ArrayMemory0 === null || cachedInt16ArrayMemory0.byteLength === 0) {
        cachedInt16ArrayMemory0 = new Int16Array(wasm.memory.buffer);
    }
    return cachedInt16ArrayMemory0;
}

let cachedInt32ArrayMemory0 = null;
function getInt32ArrayMemory0() {
    if (cachedInt32ArrayMemory0 === null || cachedInt32ArrayMemory0.byteLength === 0) {
        cachedInt32ArrayMemory0 = new Int32Array(wasm.memory.buffer);
    }
    return cachedInt32ArrayMemory0;
}

let cachedInt8ArrayMemory0 = null;
function getInt8ArrayMemory0() {
    if (cachedInt8ArrayMemory0 === null || cachedInt8ArrayMemory0.byteLength === 0) {
        cachedInt8ArrayMemory0 = new Int8Array(wasm.memory.buffer);
    }
    return cachedInt8ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    if (len <= 12) {
        const mem = getUint8ArrayMemory0();
        const end = ptr + len;
        let str = '';
        let i = ptr;
        for (; i + 4 <= end; i += 4) {
            const a = mem[i], b = mem[i + 1], c = mem[i + 2], d = mem[i + 3];
            if ((a | b | c | d) > 0x7F) break;
            str += String.fromCharCode(a, b, c, d);
        }
        for (; i < end; i++) {
            if (mem[i] > 0x7F) break;
            str += String.fromCharCode(mem[i]);
        }
        if (i === end) return str;
    }
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

let cachedUint8ClampedArrayMemory0 = null;
function getUint8ClampedArrayMemory0() {
    if (cachedUint8ClampedArrayMemory0 === null || cachedUint8ClampedArrayMemory0.byteLength === 0) {
        cachedUint8ClampedArrayMemory0 = new Uint8ClampedArray(wasm.memory.buffer);
    }
    return cachedUint8ClampedArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
        return null;
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function makeMutClosure(arg0, arg1, f) {
    const state = { a: arg0, b: arg1, cnt: 1 };
    const real = (...args) => {

        // First up with a closure we increment the internal reference
        // count. This ensures that the Rust closure environment won't
        // be deallocated while we're invoking it.
        state.cnt++;
        const a = state.a;
        state.a = 0;
        try {
            return f(a, state.b, ...args);
        } finally {
            state.a = a;
            real._wbg_cb_unref();
        }
    };
    real._wbg_cb_unref = () => {
        if (--state.cnt === 0) {
            wasm.__wbindgen_destroy_closure(state.a, state.b);
            state.a = 0;
            CLOSURE_DTORS.unregister(state);
        }
    };
    CLOSURE_DTORS.register(real, state, state);
    return real;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedInt16ArrayMemory0 = null;
    cachedInt32ArrayMemory0 = null;
    cachedInt8ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    cachedUint8ClampedArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('portfolio_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
