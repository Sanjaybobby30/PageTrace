"use strict";
const $ = id => document.getElementById(id);
const examples = [
  ["Cancellations", "When should I cancel a booking for a full refund?"],
  ["Camera loans", "How long can I borrow a camera?"],
  ["File storage", "How long does the shared drive store project files?"]
];
let pages = [], current = 1, chosen = null, sample = true;
const node = (tag, text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};
function message(text = "") {
  $("alert").hidden = !text;
  $("alert").textContent = text;
}
function busy(on) {
  for (const id of ["go","upload","reset","query"]) $(id).disabled = on;
  document.querySelectorAll("#examples button").forEach(el => el.disabled = on);
}
async function request(path, options) {
  const response = await fetch("/api/" + path, options);
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw Error(typeof detail === "string" ? detail : "Check your document and question.");
  }
  return response.json();
}
function showPage(n) {
  current = n;
  const page = pages[n - 1];
  $("pg").textContent = n + " / " + pages.length;
  $("back").disabled = n === 1;
  $("next").disabled = n === pages.length;
  $("method").textContent = page.method + (page.correction ? " · corrected " + page.correction + "°" : "");
  $("position").textContent = "Page " + n + " of " + pages.length;
  $("doclabel").textContent = sample ? "Northlight studio   /   Member guide" : "Extracted text";
  const article = $("page");
  article.replaceChildren();
  let lines = page.text.trim().split(/\n+/);
  if (sample) article.append(node("h2", lines.shift()));
  else lines = [lines.join(" ").replace(/- /g, "").replace(/\s+/g," ")];
  const match = chosen?.page === n ? chosen.text : "";
  for (const line of lines) {
    const p = node("p", line || "No readable text on this page.");
    const i = match ? line.indexOf(match) : -1;
    if (i >= 0) p.replaceChildren(line.slice(0,i),node("mark",match),line.slice(i + match.length));
    article.append(p);
  }
  const viewer = document.querySelector(".paper");
  const target = article.querySelector("mark");
  viewer.scrollTop = 0;
  if (target) {
    const delta = target.getBoundingClientRect().top - viewer.getBoundingClientRect().top;
    if (delta > viewer.clientHeight - 90) viewer.scrollTop = delta - 60;
  }
}
function jump(hit) {
  chosen = hit;
  showPage(hit.page);
  if (window.innerWidth < 931) document.querySelector(".viewer").scrollIntoView({behavior:"smooth"});
}
function showResult(data) {
  const {answer, sources, note, mode} = data;
  $("output").hidden = false;
  $("answer").textContent = answer ? answer.text : "";
  $("mode").textContent = !answer ? "No supported answer" : (mode === "search" ? "Best matching passage" : "Verified quote · Local model");
  $("actions").hidden = !answer;
  $("note").textContent = note;
  $("sources").replaceChildren();
  if (answer) {
    $("citation").textContent = "View page " + answer.page + " ↗";
    $("citation").onclick = () => jump(answer);
    $("copy").textContent = "Copy quote";
    $("copy").onclick = async () => {
      try {
        await navigator.clipboard.writeText(answer.text + " (p. " + answer.page + ")");
        $("copy").textContent = "Copied";
      } catch { message("Clipboard unavailable. Select the text to copy it."); }
    };
  }
  for (const [i, hit] of sources.entries()) {
    if (i === answer?.source) continue;
    const link = node("button", "");
    link.append(node("b", "p. " + hit.page), node("span", hit.text));
    link.onclick = () => jump(hit);
    $("sources").append(link);
  }
  $("more").hidden = !$("sources").children.length;
  $("more").querySelector("h2").textContent = answer ? "Other matches" : "Nearest passages";
  chosen = answer;
  showPage(answer?.page || 1);
}
async function search() {
  const question = $("query").value.trim();
  if (!question || !pages.length) return;
  message();
  busy(true);
  $("status").textContent = "Searching…";
  document.querySelectorAll("#examples button").forEach((b,i) => b.classList.toggle("selected", examples[i][1] === question));
  try {
    const data = await request("ask", { method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({pages: pages.map(p => ({text:p.text})), question, use_llm:$("llm").checked}) });
    showResult(data);
  } catch (e) {
    $("output").hidden = $("more").hidden = true;
    message(e.message);
  } finally { busy(false); $("status").textContent = "Local search"; }
}
async function loadSample() {
  busy(true);
  message();
  try {
    const data = await request("sample");
    sample = true;
    pages = data.pages;
    $("llm").disabled = !data.llm;
    $("llm").checked = false;
    $("model").textContent = data.llm ? "Ask Ollama to select an exact quote from the top three passages." : "Set PAGETRACE_MODEL to a local model before starting the server to enable this option.";
    $("ocr").textContent = data.ocr ? "Tesseract detected. Applies to newly opened scans." : "Install Tesseract for image files and scanned PDFs.";
    $("filename").textContent = "Studio handbook";
    $("reset").hidden = $("examples").hidden = true;
    $("examples").hidden = false;
    $("query").value = examples[0][1];
    await search();
  } catch (e) { message(e.message); }
  finally { busy(false); }
}
$("search").onsubmit = e => { e.preventDefault(); search(); };
$("back").onclick = () => showPage(current-1);
$("next").onclick = () => showPage(current+1);
$("reset").onclick = loadSample;
$("settings").onclick = () => $("options").showModal();
document.querySelectorAll(".close").forEach(b => b.onclick = () => b.closest("dialog").close());
$("upload").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  $("file").value = "";
  if (file.size > 8 * 1024 * 1024) return message("Choose a file up to 8 MB.");
  const form = new FormData();
  form.set("file",file);
  form.set("rotate",$("rotate").checked);
  busy(true);
  message("Reading the document…");
  try {
    const data = await request("read", {method:"POST", body:form});
    pages = data.pages;
    sample = false; chosen = null;
    $("reset").hidden = false;
    $("filename").textContent = file.name;
    $("query").value = "";
    $("examples").hidden = $("more").hidden = $("output").hidden = true;
    $("sources").replaceChildren();
    $("answer").textContent = "";
    showPage(1);
    message();
  } catch(e) { message(e.message); }
  finally { busy(false); $("query").focus(); }
};
for (const [topic, q] of examples) {
  const b = node("button",topic);
  b.onclick = () => { $("query").value = q; search(); };
  $("examples").append(b);
}
$("report").onclick = async () => {
  try {
    const data = await request("metrics");
    const host = $("metrics"), r = data.retrieval.hybrid;
    host.replaceChildren(
      node("b","Scan orientation"),
      node("p",Math.round(100*data.stress.accuracy) + "% accuracy across " + data.stress.images + " synthetic images from 75 pages with added blur, noise and skew. Real scans can be harder."),
      node("b","Passage ranking"),
      node("p",r.top1 + " of " + r.answerable + " answerable test questions ranked the correct passage first. " + r.correct_after_threshold + " kept the correct answer after the score cutoff."),
      node("b","Unsupported questions"),
      node("p","The system withheld an answer for " + r.abstentions_on_unsupported + " of " + r.unsupported + " unsupported questions. Review the passage before relying on it."),
      node("p","These tests cover search and orientation. They do not measure generated answers.")
    );
    $("evaluation").showModal();
  } catch(e) { message(e.message); }
};
loadSample();
