const status = document.getElementById("status");

for (const button of document.querySelectorAll(".copy")) {
  button.addEventListener("click", async () => {
    const code = button.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
      status.textContent = "Command copied";
    } catch {
      getSelection().selectAllChildren(code);
      button.textContent = "Selected";
      status.textContent = "Copy was blocked. The command is selected, so you can copy it with the keyboard.";
    }
    setTimeout(() => {
      button.textContent = "Copy";
      status.textContent = "";
    }, 2500);
  });
}

const { steps } = RECORDING;
const playhead = document.getElementById("playhead");
const desk = document.getElementById("desk");
const levels = document.getElementById("levels");
const byId = (id) => document.getElementById(id);

const frames = new Map(steps.flatMap((step) => step.memory).map((frame) => [frame.frame_id, frame]));
const uris = [...new Set([...frames.values()].map((frame) => frame.uri))];
const payloads = [...new Set([...frames.values()].map((frame) => frame.content_hash))];
const inMemory = (step, uri) => step.memory.find((frame) => frame.uri === uri);

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function cell(uri, index) {
  const frame = inMemory(steps[index], uri);
  const before = index > 0 ? inMemory(steps[index - 1], uri) : undefined;
  if (!frame) return element("span", before ? "cell gone" : "cell");
  const node = element("span", frame.frame_id === before?.frame_id ? "cell held" : "cell drawn");
  node.dataset.payload = payloads.indexOf(frame.content_hash);
  if (node.classList.contains("drawn")) node.append(element("b", "", frame.frame_id));
  return node;
}

function sharedStart(a, b) {
  const words = b.split(" ");
  const same = a.split(" ").findIndex((word, i) => word !== words[i]);
  return a.split(" ").slice(0, same).join(" ");
}

function cel(frame, text) {
  const node = element("span", "cel", text);
  node.dataset.payload = payloads.indexOf(frame.content_hash);
  return node;
}

function drawAnswer(answer) {
  const versions = [...frames.values()].filter((frame) => frame.uri === answer.uri);
  const other = versions.find((frame) => frame !== answer);
  const start = other ? sharedStart(answer.content, other.content) : "";
  byId("answer").replaceChildren(start, " ", cel(answer, answer.content.slice(start.length).trim()));

  const old = versions.findLast((frame) => frame.frame_id < answer.frame_id);
  byId("old").replaceChildren();
  if (old) {
    const changed = steps.find((step) => inMemory(step, answer.uri)?.frame_id === answer.frame_id);
    byId("old").append(cel(old, old.content.slice(start.length).trim()), ` until commit ${changed.commit_seq}`);
  }
}

function describe(step) {
  return step.frames.map((frame) => {
    if (frame.op === "tombstone") return `${frame.title} deleted`;
    if (frame.supersedes) return `${frame.title} changed: frame ${frame.frame_id} supersedes frame ${frame.supersedes}`;
    const text = frames.get(frame.frame_id);
    const source = [...frames.values()].find((other) => other.content_hash === text.content_hash);
    return source.frame_id < frame.frame_id
      ? `${frame.title} added: same text as frame ${source.frame_id}, stored once`
      : `${frame.title} added`;
  }).join(", ");
}

function show() {
  const index = Number(playhead.value);
  const step = steps[index];
  const answer = frames.get(step.answer);
  const event = describe(step);

  desk.style.setProperty("--at", index);
  drawAnswer(answer);
  byId("provenance").textContent = `frame ${answer.frame_id}, as_of=${step.commit_seq}`;
  byId("rest").replaceChildren(...step.memory
    .filter((frame) => frame.frame_id !== answer.frame_id)
    .map((frame) => element("li", "", `${frame.title}: ${frame.content}`)));
  byId("event").textContent = `Commit ${step.commit_seq}. ${event}.`;
  playhead.setAttribute("aria-valuetext", `Commit ${step.commit_seq}: ${event}`);
  levels.querySelectorAll(".cell").forEach((node) => {
    node.classList.toggle("later", Number(node.dataset.index) > index);
  });
  [...byId("numbers").children].forEach((node, i) => node.classList.toggle("on", i === index));
}

desk.style.setProperty("--columns", steps.length);
playhead.max = steps.length - 1;
playhead.value = steps.length - 1;
steps.forEach((step) => byId("numbers").append(element("span", "", step.commit_seq)));
for (const uri of uris) {
  const title = [...frames.values()].find((frame) => frame.uri === uri).title;
  const level = element("div", "level");
  const cells = element("div", "cells");
  steps.forEach((_, index) => {
    const node = cell(uri, index);
    node.dataset.index = index;
    cells.append(node);
  });
  level.append(element("span", "source", title), cells);
  levels.append(level);
}

playhead.addEventListener("input", () => {
  show();
  byId("now").textContent = frames.get(steps[playhead.value].answer).content;
});
levels.addEventListener("click", (event) => {
  const target = event.target.closest(".cell");
  if (!target) return;
  playhead.value = target.dataset.index;
  playhead.dispatchEvent(new Event("input"));
});
byId("sheet").hidden = false;
byId("key").hidden = false;
show();
