// Derive line paths (not a renderable mesh) from the CC BY-SA Brain Project atlas.
// Usage: node tools/build-brain-contours.cjs /path/to/brain.glb > src/data/brain-contours.json
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const decoderPath = path.join(__dirname, '../node_modules/three/examples/jsm/libs/draco/gltf/draco_decoder.js');
const decoderModule = new Module(decoderPath, module);
decoderModule._compile(fs.readFileSync(decoderPath, 'utf8'), decoderPath);
const input = fs.readFileSync(process.argv[2]);
const jsonLength = input.readUInt32LE(12);
const gltf = JSON.parse(input.subarray(20, 20 + jsonLength));
const binary = input.subarray(28 + jsonLength);
const length = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));

function traceSlice(vertices, faces, axis, plane) {
  const edges = new Map();
  const segments = new Set();
  const key = (p) => p.map(v => Math.round(v * 1000000)).join(',');
  const join = (a, b) => {
    const ka = key(a), kb = key(b);
    if (ka === kb) return;
    for (const [k, p] of [[ka, a], [kb, b]]) if (!edges.has(k)) edges.set(k, {p, links: new Set()});
    edges.get(ka).links.add(kb);
    edges.get(kb).links.add(ka);
    segments.add(ka);
    segments.add(kb);
  };
  for (let i = 0; i < faces.length; i += 3) {
    const hits = [];
    for (let j = 0; j < 3; j++) {
      const a = vertices[faces[i+j]], b = vertices[faces[i+(j+1)%3]];
      if ((a[axis] < plane) === (b[axis] < plane)) continue;
      const t = (plane - a[axis]) / (b[axis] - a[axis]);
      hits.push(a.map((v, k) => k === axis ? plane : v + t * (b[k] - v)));
    }
    if (hits.length === 2) join(...hits);
  }
  const paths = [];
  const walk = (start) => {
    let current = start;
    const points = [edges.get(start).p];
    while (edges.get(current).links.size) {
      const next = edges.get(current).links.values().next().value;
      const node = edges.get(current), nextNode = edges.get(next);
      node.links.delete(next);
      nextNode.links.delete(current);
      if (!node.links.size) segments.delete(current);
      if (!nextNode.links.size) segments.delete(next);
      points.push(nextNode.p);
      current = next;
      if (current === start) break;
    }
    return points;
  };
  for (const k of segments) if (edges.get(k).links.size === 1) paths.push(walk(k));
  while (segments.size) paths.push(walk(segments.values().next().value));
  return paths;
}

async function main() {
  const draco = await decoderModule.exports({});
  const decoder = new draco.Decoder();
  const candidates = [];
  const meshes = [];
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const node of gltf.nodes) {
    const { bx_cat: region, bx_label: label } = node.extras ?? {};
    if (!(region === 'cortex' || region === 'cerebellum' ||
      (region === 'brainstem' && ['Midbrain', 'Pons', 'Medulla oblongata', 'Pyramid of medulla oblongata'].includes(label)))) continue;
    const primitive = gltf.meshes[node.mesh].primitives[0];
    const ext = primitive.extensions.KHR_draco_mesh_compression;
    const view = gltf.bufferViews[ext.bufferView];
    const buffer = new draco.DecoderBuffer();
    buffer.Init(binary.subarray(view.byteOffset, view.byteOffset + view.byteLength), view.byteLength);
    const mesh = new draco.Mesh();
    const status = decoder.DecodeBufferToMesh(buffer, mesh);
    if (!status.ok()) throw new Error(status.error_msg());
    const attr = decoder.GetAttributeByUniqueId(mesh, ext.attributes.POSITION);
    const coords = new draco.DracoFloat32Array();
    decoder.GetAttributeFloatForAllPoints(mesh, attr, coords);
    const lo = [...min].fill(Infinity), hi = [...max].fill(-Infinity);
    const vertices = Array.from({length: mesh.num_points()}, (_, i) => lo.map((_, k) => {
      const v = coords.GetValue(i * 3 + k);
      min[k] = Math.min(min[k], v); max[k] = Math.max(max[k], v);
      lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v);
      return v;
    }));
    const face = new draco.DracoInt32Array();
    const faces = new Int32Array(mesh.num_faces() * 3);
    for (let i = 0; i < mesh.num_faces(); i++) {
      decoder.GetFaceFromMesh(mesh, i, face);
      for (let j = 0; j < 3; j++) faces[i * 3 + j] = face.GetValue(j);
    }
    meshes.push({region, vertices, faces, lo, hi});
    for (const object of [face, coords, mesh, buffer]) draco.destroy(object);
  }
  draco.destroy(decoder);
  const scale = 7.0 / Math.max(...max.map((v, i) => v-min[i]));
  const center = min.map((v, i) => (v+max[i])/2);
  for (const { region, vertices, faces, lo, hi } of meshes) {
    for (let axis = 0; axis < 3; axis++) {
      const spacing = (axis === 0 ? 0.38 : 0.48) / scale;
      for (let p = (Math.floor(lo[axis] / spacing) + 0.37) * spacing; p < hi[axis]; p += spacing) {
        if (p <= lo[axis]) continue;
        for (const points of traceSlice(vertices, faces, axis, p)) {
          const distances = [0];
          for (let i = 1; i < points.length; i++) distances.push(distances[i-1] + length(points[i-1], points[i]));
          const total = distances.at(-1);
          if (total * scale < (region === 'brainstem' ? 0.28 : 0.55)) continue;
          // Uniform arc-length sampling keeps notes and moving pulses evenly spaced.
          const count = Math.max(8, Math.ceil(total * scale / 0.07));
          let j = 1;
          const coords = [];
          for (let i = 0; i <= count; i++) {
            const at = total * i / count;
            while (j < distances.length - 1 && distances[j] < at) j++;
            const t = (at - distances[j-1]) / (distances[j] - distances[j-1] || 1);
            for (let k = 0; k < 3; k++) coords.push(Math.round(1000 * scale * (points[j-1][k] + (points[j][k] - points[j-1][k]) * t - center[k])));
          }
          candidates.push({region, coords, total});
        }
      }
    }
  }
  // Keep region proportions stable and distribute each region across the path list.
  const budget = {cortex: 405, cerebellum: 83, brainstem: 32};
  const paths = [];
  for (const [region, limit] of Object.entries(budget)) {
    candidates.filter(p => p.region === region).sort((a,b) => b.total-a.total).slice(0,limit).forEach((p,i,list) => {
      paths.push({coords: p.coords, order: ((i * 0.61803398875) % 1) + 0.001 * i/list.length});
    });
  }
  paths.sort((a,b) => a.order-b.order);
  process.stdout.write(JSON.stringify(paths.map(p => p.coords)) + '\n');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
