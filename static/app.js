const fileInput = document.getElementById("file-input");
const uploadButton = document.getElementById("upload-button");
const resetButton = document.getElementById("reset-button");
const uploadStatus = document.getElementById("upload-status");
const uploadErrors = document.getElementById("upload-errors");
const uploadErrorList = document.getElementById("upload-error-list");
const fileList = document.getElementById("file-list");
const emptyFiles = document.getElementById("empty-files");
const sessionStatus = document.getElementById("session-status");
const modelSummary = document.getElementById("model-summary");
const chatLog = document.getElementById("chat-log");
const questionInput = document.getElementById("question-input");
const askButton = document.getElementById("ask-button");
const chatStatus = document.getElementById("chat-status");

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "The request could not be completed.");
  }
  return data;
}

function appendText(parent, tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  parent.appendChild(element);
  return element;
}

function renderFiles(files) {
  fileList.replaceChildren();
  emptyFiles.hidden = files.length > 0;
  files.forEach((file) => {
    const item = document.createElement("li");
    const name = appendText(
      item,
      "span",
      "file-list__name",
      `${file.name} — ${file.type}, ${file.chunks} indexed section(s)`
    );
    name.title = file.name;
    const remove = appendText(item, "button", "file-list__remove", "Remove");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.addEventListener("click", () => removeFile(file.id));
    fileList.appendChild(item);
  });
  sessionStatus.textContent = `${files.length} file${files.length === 1 ? "" : "s"} in this temporary session`;
}

async function refreshStatus() {
  const data = await requestJson("/api/status");
  renderFiles(data.files);
  modelSummary.textContent =
    `Embedding: ${data.embedding_model} · Text model: ${data.generation_model} · ` +
    `Image model: ${data.vision_model} · ${data.chunk_count} indexed section(s)`;
}

function showUploadErrors(errors) {
  uploadErrorList.replaceChildren();
  uploadErrors.hidden = errors.length === 0;
  errors.forEach((message) => appendText(uploadErrorList, "li", "", message));
}

uploadButton.addEventListener("click", async () => {
  const selected = Array.from(fileInput.files || []);
  showUploadErrors([]);
  if (!selected.length) {
    showUploadErrors(["Select at least one file first."]);
    return;
  }

  const formData = new FormData();
  selected.forEach((file) => formData.append("files", file));
  uploadButton.disabled = true;
  uploadStatus.hidden = false;
  uploadStatus.textContent = "Reading, embedding and indexing your files. This may take a little while.";
  try {
    const data = await requestJson("/api/upload", { method: "POST", body: formData });
    const added = data.results.filter((item) => item.status === "ok").length;
    const errors = data.results
      .filter((item) => item.status !== "ok")
      .map((item) => `${item.name || "File"}: ${item.error}`);
    uploadStatus.textContent = `Indexed ${added} file${added === 1 ? "" : "s"}.`;
    showUploadErrors(errors);
    fileInput.value = "";
    await refreshStatus();
  } catch (error) {
    showUploadErrors([error.message]);
    uploadStatus.textContent = "Upload failed.";
  } finally {
    uploadButton.disabled = false;
  }
});

async function removeFile(fileId) {
  try {
    await requestJson(`/api/files/${encodeURIComponent(fileId)}`, { method: "DELETE" });
    await refreshStatus();
  } catch (error) {
    showUploadErrors([error.message]);
  }
}

resetButton.addEventListener("click", async () => {
  try {
    await requestJson("/api/reset", { method: "POST" });
    chatLog.replaceChildren();
    fileInput.value = "";
    uploadStatus.hidden = true;
    showUploadErrors([]);
    chatStatus.textContent = "";
    await refreshStatus();
  } catch (error) {
    showUploadErrors([error.message]);
  }
});

function appendChatMessage(label, text, sources = []) {
  const message = document.createElement("article");
  message.className = "chat-message";
  appendText(message, "p", "chat-message__label", label);
  appendText(message, "p", "chat-message__answer", text);
  if (sources.length) {
    const sourceText = sources
      .map((source, index) => `[${index + 1}] ${source.name} (${source.location})`)
      .join("\n");
    appendText(message, "p", "chat-message__sources", `Sources:\n${sourceText}`);
  }
  chatLog.appendChild(message);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function askQuestion() {
  const question = questionInput.value.trim();
  if (!question) {
    chatStatus.textContent = "Enter a question.";
    questionInput.focus();
    return;
  }
  askButton.disabled = true;
  chatStatus.textContent = "Searching your files and generating an answer.";
  appendChatMessage("You", question);
  try {
    const result = await requestJson("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    appendChatMessage("Answer", result.answer, result.sources);
    questionInput.value = "";
    chatStatus.textContent = "";
  } catch (error) {
    chatStatus.textContent = error.message;
  } finally {
    askButton.disabled = false;
  }
}

askButton.addEventListener("click", askQuestion);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    askQuestion();
  }
});

refreshStatus().catch((error) => {
  sessionStatus.textContent = error.message;
});
