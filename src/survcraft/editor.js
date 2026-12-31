// Front end of survcraft.editor.ModelEditor (an anywidget module): a
// left-to-right data-flow diagram of a SurvivalPredictor, drawn with plain
// HTML boxes and an SVG layer for the lines. It uses no external resources.
// All survcraft knowledge comes from the "catalog" trait and from the
// interface widths computed by the kernel ("dims" messages, see editor.py).

const label = (name) => name.replace(/SurvivalBuilder$/, "").replace(/Builder$/, "");
const clone = (x) => JSON.parse(JSON.stringify(x));
const show = (value) => (typeof value === "string" ? value : JSON.stringify(value));
const SLOT_TEXT = { input: "+ input module", survival: "+ survival module", loss: "+ loss" };

function h(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  for (const child of children) if (child != null) node.append(child);
  return node;
}

function button(text, title, onClick, className = "sc-icon") {
  const b = h("button", className, text);
  b.type = "button";
  b.title = title;
  b.onclick = (e) => {
    e.stopPropagation();
    onClick(b);
  };
  return b;
}

// ---------- parameter dialog ----------

// One labelled form control; read() returns the parsed value or throws.
function makeField(param, value) {
  const row = h("div", "sc-field");
  const name = h("label", null, param.name);
  name.title = param.doc || param.name;
  row.append(name);

  if (param.type === "bool") {
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = Boolean(value);
    row.append(box);
    return { row, read: () => box.checked };
  }
  if (param.type === "choice" || param.type === "activation") {
    const select = document.createElement("select");
    const options = [...(param.nullable ? [null] : []), ...param.choices];
    options.forEach((choice, i) => select.add(new Option(choice === null ? "None" : String(choice), i)));
    select.selectedIndex = Math.max(0, options.indexOf(value));
    row.append(select);
    return { row, read: () => options[select.selectedIndex] };
  }

  const text = document.createElement("input");
  text.type = "text";
  text.value = value == null ? "" : param.type === "int_list" ? value.join(", ") : show(value);
  text.placeholder = param.nullable ? "None" : param.type === "int_list" ? "e.g. 32, 16" : "";
  row.append(text);
  const isInt = (s) => /^[+-]?\d+$/.test(s);
  const read = () => {
    const t = text.value.trim();
    if (t === "") {
      if (param.type === "int_list") return [];
      if (param.nullable) return null;
      throw new Error(`${param.name} is required`);
    }
    if (param.type === "int") {
      if (!isInt(t)) throw new Error(`${param.name} must be an integer`);
      return parseInt(t, 10);
    }
    if (param.type === "float") {
      const x = Number(t);
      if (!Number.isFinite(x)) throw new Error(`${param.name} must be a number`);
      return x;
    }
    if (param.type === "int_list") {
      const items = t.split(/[\s,]+/).filter(Boolean);
      if (!items.every(isInt)) throw new Error(`${param.name} must be integers separated by commas`);
      return items.map((s) => parseInt(s, 10));
    }
    try {
      return JSON.parse(t); // numbers, lists, objects, null...
    } catch {
      return t; // anything else is a plain string, e.g. a device name
    }
  };
  return { row, read };
}

function openDialog(root, entry, params, onApply) {
  const overlay = h("div", "sc-overlay");
  const dialog = h("div", "sc-dialog", h("h3", null, entry.name), h("p", "sc-doc", entry.doc));
  overlay.append(dialog);
  const fields = entry.params.map((p) => [p.name, makeField(p, params[p.name])]);
  fields.forEach(([, f]) => dialog.append(f.row));
  const error = h("div", "sc-dialog-error");
  const close = () => overlay.remove();
  const apply = () => {
    try {
      onApply(Object.fromEntries(fields.map(([name, f]) => [name, f.read()])));
      close();
    } catch (e) {
      error.textContent = e.message;
    }
  };
  dialog.append(
    error,
    h("div", "sc-dialog-buttons", button("Cancel", "Discard changes", close, "sc-button"), button("OK", "Apply", apply, "sc-button sc-primary")),
  );
  overlay.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
    if (e.key === "Enter" && e.target.tagName !== "SELECT") apply();
  });
  root.append(overlay);
  dialog.querySelector("input, select")?.focus();
}

// ---------- menus ----------

function openMenu(root, anchor, entries, onPick) {
  root.querySelector(".sc-menu")?.remove();
  const menu = h("div", "sc-menu");
  for (const entry of entries) {
    const item = h("div", "sc-menu-item", label(entry.name));
    item.title = `${entry.name}: ${entry.doc}`;
    item.onclick = (e) => {
      e.stopPropagation();
      menu.remove();
      onPick(entry);
    };
    menu.append(item);
  }
  const a = anchor.getBoundingClientRect();
  const r = root.getBoundingClientRect();
  menu.style.left = `${a.left - r.left}px`;
  menu.style.top = `${a.bottom - r.top + 2}px`;
  root.append(menu);
  const dismiss = (e) => {
    if (!menu.contains(e.target)) {
      menu.remove();
      document.removeEventListener("pointerdown", dismiss, true);
    }
  };
  document.addEventListener("pointerdown", dismiss, true);
}

// ---------- the editor ----------

function createEditor(model, root, canvas) {
  const catalog = model.get("catalog");
  const kinds = (kind) => Object.values(catalog).filter((e) => e.kind === kind);
  let spec = clone(model.get("spec"));
  let dims = {};
  const history = [JSON.stringify(spec)];
  let position = 0;
  let edges = [];
  let request = 0;
  let timer = null;
  const ui = {};

  const setStatus = (message) => {
    ui.status.textContent = message;
    ui.status.classList.toggle("sc-error", /^(Error|Cannot)/.test(message));
  };

  function requestDims() {
    clearTimeout(timer);
    timer = setTimeout(() => model.send({ type: "dims", id: ++request, spec }), 80);
  }

  function edit(change) {
    change();
    history.splice(position + 1);
    history.push(JSON.stringify(spec));
    position = history.length - 1;
    setStatus("Unsaved changes");
    render();
    requestDims();
  }

  function travel(step) {
    const next = position + step;
    if (next < 0 || next >= history.length) return;
    position = next;
    spec = JSON.parse(history[position]);
    setStatus("Unsaved changes");
    render();
    requestDims();
  }

  // ----- building blocks -----

  function port(side) {
    return h("span", `sc-port sc-port-${side}`);
  }

  function summary(entry, node) {
    const changed = entry.params
      .filter((p) => JSON.stringify(node.params?.[p.name]) !== JSON.stringify(p.default))
      .map((p) => `${p.name}=${show(node.params[p.name])}`);
    return changed.length ? h("div", "sc-summary", changed.join(", ")) : null;
  }

  // Box header buttons; `replace(node)` puts a node (or null) in the slot,
  // `remove()` deletes the slot entry.
  function headButtons(entry, node, replace, remove) {
    const buttons = h("span", "sc-buttons");
    if (entry.params.length) {
      buttons.append(button("⚙", "Parameters", () =>
        openDialog(root, entry, node.params, (values) => edit(() => (node.params = values))),
      ));
    }
    if (replace) {
      buttons.append(button("⇄", "Change module", (b) =>
        openMenu(root, b, kinds(entry.kind), (picked) =>
          edit(() => replace({ ...clone(picked.default), ...(entry.kind === "loss" ? { coeff: node.coeff } : {}) })),
        ),
      ));
      buttons.append(button("✕", "Remove", () => edit(remove)));
    }
    return buttons;
  }

  // A slot: a module box, or a placeholder opening a menu of compatible modules.
  // Returns {el, inPort, outPort}. `removable` marks list entries above the minimum.
  function slot(accepts, node, path, replace, remove, removable = false) {
    if (node == null) {
      const inPort = port("in");
      const outPort = port("out");
      const drop = removable ? button("✕", "Remove this entry", () => edit(remove)) : null;
      const empty = h("div", "sc-empty", inPort, SLOT_TEXT[accepts], drop, outPort);
      empty.onclick = () => openMenu(root, empty, kinds(accepts), (picked) => edit(() => replace(clone(picked.default))));
      return { el: empty, inPort, outPort };
    }
    return accepts === "loss" ? lossBox(node, replace, remove) : moduleBox(node, path, replace, remove);
  }

  function moduleBox(node, path, replace, remove) {
    const entry = catalog[node.class];
    const inPort = port("in");
    const outPort = port("out");
    const title = h("span", "sc-title", label(entry.name));
    title.title = `${entry.name}: ${entry.doc}`;
    const box = h("div", `sc-box sc-${entry.kind}`, inPort, outPort, h("div", "sc-head", title, headButtons(entry, node, replace, remove)));
    const info = dims[path] ?? {};
    const body = h("div", "sc-body", summary(entry, node));
    box.append(body);
    if (!entry.slots.length) {
      if (info.own?.length) body.append(h("div", "sc-own", info.own.map(([n, w]) => `${n} · ${w}`).join("   ")));
      return { el: box, inPort, outPort };
    }

    // container: own parameters and components, fed from the box input
    const inner = h("div", "sc-inner");
    body.append(inner);
    for (const [name, width] of info.own ?? []) {
      const chipIn = port("in");
      inner.append(h("div", "sc-row", h("div", "sc-chip sc-param", chipIn, `${name} · ${width}`)));
      edges.push([inPort, chipIn, null]);
    }
    const stacking = (info.causes ?? 1) > 1;
    for (const s of entry.slots) {
      const value = node.slots[s.name];
      const items = s.list ? value : [value];
      items.forEach((child, i) => {
        const childPath = `${path}/${s.name}` + (s.list ? `/${i}` : "");
        const put = (n) => (s.list ? (value[i] = n) : (node.slots[s.name] = n));
        const drop = () => (s.list && value.length > s.min ? value.splice(i, 1) : put(null));
        const part = slot(s.accepts, child, childPath, put, drop, s.list && value.length > s.min);
        const feed = info.feeds?.[childPath];
        const row = h("div", "sc-row");
        if (feed && feed.source !== "input") {
          const thetaOut = port("out");
          row.append(h("div", "sc-chip sc-theta", `θ ${feed.source} · ${feed.width}`, thetaOut));
          edges.push([thetaOut, part.inPort, null]);
        } else {
          edges.push([inPort, part.inPort, feed ? String(feed.width) : "?"]);
        }
        row.append(part.el);
        inner.append(row);
        edges.push([part.outPort, outPort, stacking ? `cause ${i + 1}` : null]);
      });
      if (s.list) {
        inner.append(h("div", "sc-row", button(`+ add to ${s.name}`, `Add an entry to ${s.name}`, () => edit(() => value.push(null)), "sc-add")));
      }
    }
    return { el: box, inPort, outPort };
  }

  function lossBox(node, replace, remove) {
    const entry = catalog[node.class];
    const coeff = document.createElement("input");
    coeff.className = "sc-coeff";
    coeff.value = String(node.coeff ?? 1);
    coeff.title = "Coefficient of this loss in the sum";
    coeff.onchange = () => {
      const x = Number(coeff.value);
      if (coeff.value.trim() === "" || !Number.isFinite(x)) {
        coeff.value = String(node.coeff ?? 1);
        return setStatus("Error: the coefficient must be a number");
      }
      edit(() => (node.coeff = x));
    };
    const title = h("span", "sc-title", entry.name);
    title.title = `${entry.name}: ${entry.doc}`;
    const box = h("div", "sc-box sc-loss", h("div", "sc-head", coeff, h("span", "sc-times", "×"), title, headButtons(entry, node, replace, remove)), h("div", "sc-body", summary(entry, node)));
    return { el: box, inPort: null, outPort: null };
  }

  // ----- whole diagram -----

  function render() {
    root.querySelector(".sc-menu")?.remove();
    edges = [];
    const predictor = catalog[spec.class];
    const flow = h("div", "sc-flow");

    const xOut = port("out");
    const xChip = h("div", "sc-chip sc-data", "X · features", xOut);
    flow.append(xChip);

    const input = slot("input", spec.slots.input, "input", (n) => (spec.slots.input = n), () => (spec.slots.input = null));
    const survival = slot("survival", spec.slots.survival, "survival", (n) => (spec.slots.survival = n), () => (spec.slots.survival = null));
    flow.append(input.el, survival.el);
    edges.push([xOut, input.inPort, String(dims.input?.in ?? "d")]);
    edges.push([input.outPort, survival.inPort, String(dims.input?.out ?? "?")]);

    // losses: a framed sum, fed by the predicted distribution and the targets
    const losses = spec.slots.loss;
    const distIn = port("in");
    const yIn = port("top");
    const lossOut = port("out");
    const frame = h("div", "sc-box sc-losses", distIn, yIn, lossOut, h("div", "sc-head", h("span", "sc-title", "Loss = Σ cᵢ · Lᵢ")));
    const terms = h("div", "sc-inner");
    losses.forEach((term, i) => {
      const put = (n) => (losses[i] = n);
      const drop = () => (losses.length > 1 ? losses.splice(i, 1) : put(null));
      terms.append(h("div", "sc-row", slot("loss", term, `loss/${i}`, put, drop, losses.length > 1).el));
    });
    terms.append(h("div", "sc-row", button("+ add loss", "Add a loss term", () => edit(() => losses.push(null)), "sc-add")));
    frame.append(h("div", "sc-body", terms));
    const yOut = port("bottom");
    const lossColumn = h("div", "sc-loss-column", h("div", "sc-chip sc-data", "y · event, time", yOut), frame);
    flow.append(lossColumn);
    const causes = dims.survival?.causes;
    edges.push([survival.outPort, distIn, causes ? `distribution · ${causes} cause${causes > 1 ? "s" : ""}` : "distribution"]);
    edges.push([yOut, yIn, null, true]); // vertical, from above
    const resultIn = port("in");
    flow.append(h("div", "sc-chip sc-result", resultIn, "scalar loss"));
    edges.push([lossOut, resultIn, null]);

    const title = h("span", "sc-title", predictor.name);
    title.title = `${predictor.name}: ${predictor.doc}`;
    const frameHead = h("div", "sc-head", title, headButtons(predictor, spec, null, null), summary(predictor, spec));
    ui.diagram.replaceChildren(h("div", "sc-predictor", frameHead, flow));
    ui.undo.disabled = position === 0;
    ui.redo.disabled = position === history.length - 1;
    requestAnimationFrame(drawLines);
  }

  function drawLines() {
    const svg = ui.lines;
    const base = canvas.getBoundingClientRect();
    const at = (el) => {
      const r = el.getBoundingClientRect();
      return [r.left + r.width / 2 - base.left + canvas.scrollLeft, r.top + r.height / 2 - base.top + canvas.scrollTop];
    };
    svg.setAttribute("width", ui.diagram.scrollWidth);
    svg.setAttribute("height", ui.diagram.scrollHeight);
    svg.replaceChildren();
    const NS = "http://www.w3.org/2000/svg";
    const labels = [];
    for (const [from, to, text, vertical] of edges) {
      if (!from || !to || !from.isConnected || !to.isConnected) continue;
      const [x1, y1] = at(from);
      const [x2, y2] = at(to);
      const dx = Math.max(24, Math.abs(x2 - x1) / 2);
      const dy = Math.max(12, Math.abs(y2 - y1) / 2);
      const path = document.createElementNS(NS, "path");
      const controls = vertical ? `${x1},${y1 + dy} ${x2},${y2 - dy}` : `${x1 + dx},${y1} ${x2 - dx},${y2}`;
      path.setAttribute("d", `M${x1},${y1} C${controls} ${x2},${y2}`);
      path.setAttribute("class", "sc-line");
      svg.append(path);
      if (text) labels.push([text, (x1 + x2) / 2, (y1 + y2) / 2]);
    }
    for (const [text, x, y] of labels) {
      const t = document.createElementNS(NS, "text");
      t.setAttribute("x", x);
      t.setAttribute("y", y + 4);
      t.setAttribute("class", "sc-line-label");
      t.textContent = text;
      svg.append(t);
      const b = t.getBBox();
      const bg = document.createElementNS(NS, "rect");
      for (const [k, v] of Object.entries({ x: b.x - 3, y: b.y - 1, width: b.width + 6, height: b.height + 2, rx: 3 })) bg.setAttribute(k, v);
      bg.setAttribute("class", "sc-line-label-bg");
      svg.insertBefore(bg, t);
    }
  }

  // Names of empty slots, or an empty list when the spec is complete.
  function missing(node, where, out) {
    const entry = catalog[node.class];
    for (const s of entry.slots) {
      const value = node.slots[s.name];
      const items = s.list ? value : [value];
      items.forEach((child, i) => {
        const name = `${where}${s.name}${s.list ? ` ${i + 1}` : ""}`;
        if (child == null) out.push(name);
        else if (s.accepts !== "loss") missing(child, `${label(child.class)} `, out);
      });
    }
    return out;
  }

  function save() {
    const empty = missing(spec, "", []);
    if (empty.length) return setStatus(`Cannot save: ${empty.join(", ")} ${empty.length > 1 ? "are" : "is"} empty`);
    setStatus("Saving…");
    model.send({ type: "save", spec });
  }

  ui.save = button("Save changes", "Build the predictor in the kernel", save, "sc-button sc-primary");
  ui.undo = button("↶ Undo", "Undo", () => travel(-1), "sc-button");
  ui.redo = button("↷ Redo", "Redo", () => travel(+1), "sc-button");
  ui.status = h("span", "sc-status");
  ui.diagram = h("div", "sc-diagram");
  ui.lines = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  ui.lines.setAttribute("class", "sc-lines");
  canvas.append(ui.lines, ui.diagram);

  const onMessage = (msg) => {
    if (msg?.type === "dims" && msg.id === request) {
      dims = msg.dims;
      render();
    }
  };
  return { ui, render, requestDims, drawLines, onMessage, setStatus };
}

async function render({ model, el }) {
  const root = h("div", "sc-editor");
  const canvas = h("div", "sc-canvas");
  const editor = createEditor(model, root, canvas);
  const { ui } = editor;
  const pre = h("pre");
  const codeBox = h("details", "sc-code", h("summary", null, "Generated code (last save)"), pre);
  codeBox.open = true;
  root.append(h("div", "sc-toolbar", ui.save, ui.undo, ui.redo, ui.status), canvas, codeBox);
  el.append(root);

  const onStatus = () => editor.setStatus(model.get("status"));
  const onCode = () => (pre.textContent = model.get("code"));
  const onCustom = (msg) => editor.onMessage(msg);
  model.on("change:status", onStatus);
  model.on("change:code", onCode);
  model.on("msg:custom", onCustom);
  onStatus();
  onCode();

  // positions can only be measured once the element is on the page
  while (!root.isConnected) await new Promise((resolve) => requestAnimationFrame(resolve));
  editor.render();
  editor.requestDims();
  const observer = new ResizeObserver(() => editor.drawLines());
  observer.observe(ui.diagram);
  return () => {
    observer.disconnect();
    model.off("change:status", onStatus);
    model.off("change:code", onCode);
    model.off("msg:custom", onCustom);
  };
}

export default { render };
