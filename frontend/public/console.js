const find = (selector) => document.querySelector(selector);
const page = document.body.dataset.page;

async function request(path, method = "GET", body) {
  const response = await fetch(`/api/console${path}`, {
    method,
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "Check the fields and try again.";
    throw Object.assign(new Error(detail), { status: response.status });
  }
  return data;
}

function message(node, text = "", tone = "info") {
  node.textContent = text;
  node.hidden = !text;
  node.dataset.tone = tone;
}

async function perform(button, action, output = find("#console-message")) {
  button.disabled = true;
  message(output);
  try {
    await action();
  } catch (error) {
    showError(output, error);
  } finally {
    button.disabled = false;
  }
}

function showError(output, error) {
  if (page && error.status === 401) {
    location.assign(`/login?next=${encodeURIComponent(location.pathname)}`);
    return;
  }
  message(output, error.message, "error");
}

function onForm(form, action, output) {
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const fields = Object.fromEntries(new FormData(form));
    perform(event.submitter, () => action(fields, form), output);
  });
}

function record(title, metadata, action, handler) {
  const item = document.createElement("li");
  const description = document.createElement("div");
  const name = document.createElement("strong");
  const details = document.createElement("p");
  name.textContent = title;
  details.textContent = metadata;
  description.append(name, details);
  item.append(description);
  if (handler) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = action;
    button.className = "text-action";
    button.setAttribute("aria-label", `${action} ${title}`);
    button.addEventListener("click", () => perform(button, handler));
    item.append(button);
  }
  return item;
}

function clearCreatedKey() {
  find("#created-key").value = "";
  find("#secret-box").hidden = true;
}

function renderOverview(workspace) {
  find("#provider-stat").textContent = workspace.provider ? "OpenRouter" : "Not connected";
  find("#key-stat").textContent = workspace.keys.length;
  find("#provider-step").textContent = workspace.provider ? "Key saved" : "Save a provider key";
  find("#key-step").textContent = workspace.keys.length ? "Gateway key available" : "Authenticate client requests";
}

function renderProviderStatus(provider) {
  const saved = Boolean(provider);
  const status = find("#provider-status");
  status.textContent = saved ? "Key saved" : "Not connected";
  status.dataset.saved = String(saved);
  if (page === "openrouter") {
    find("#open-provider").textContent = saved ? "Update API key" : "Add API key";
    find("#provider-heading").textContent = saved ? "Update OpenRouter API key" : "Connect OpenRouter";
  }
}

function renderOpenRouter(workspace) {
  renderProviderStatus(workspace.provider);
  const models = workspace.models.map(({model_name, model_id, builtin}) => {
    const item = document.createElement("li");
    const name = document.createElement("code");
    name.textContent = model_name;
    const actions = document.createElement("div");
    actions.className = "model-actions";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "text-action";
    copy.textContent = "Copy";
    copy.setAttribute("aria-label", `Copy ${model_name}`);
    copy.addEventListener("click", () => perform(copy, async () => {
      await navigator.clipboard.writeText(model_name);
      message(find("#console-message"), "Model name copied.", "success");
    }));
    actions.append(copy);
    if (!builtin) {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "text-action";
      remove.textContent = "Remove";
      remove.setAttribute("aria-label", `Remove ${model_name}`);
      remove.addEventListener("click", () => perform(remove, async () => {
        if (!window.confirm(`Remove “${model_name}” from this list?`)) return;
        await request(`/providers/openrouter/models?${new URLSearchParams({model_id})}`, "DELETE");
        await refresh();
        find("#open-model").focus();
        message(find("#console-message"), "Model removed.", "success");
      }));
      actions.append(remove);
    }
    item.append(name, actions);
    return item;
  });
  find("#provider-models").replaceChildren(...models);
}

function renderKeys(workspace) {
  find("#key-list").replaceChildren(...workspace.keys.map((key) => record(
    key.name, `${key.prefix}… · ${new Date(key.created_at).toLocaleDateString()}`, "Revoke",
    async () => {
      if (!window.confirm(`Revoke “${key.name}”?`)) return;
      await request(`/keys/${encodeURIComponent(key.prefix)}`, "DELETE");
      if (find("#created-key").value.startsWith(key.prefix)) clearCreatedKey();
      await refresh();
      message(find("#console-message"), "Gateway key revoked.", "success");
    },
  )));
  const empty = find("#keys-empty");
  empty.textContent = "No gateway keys yet.";
  empty.hidden = workspace.keys.length > 0;
}

async function refresh() {
  if (page === "openrouter") {
    renderOpenRouter(await request("/providers/openrouter"));
    return;
  }
  const renderers = {
    overview: renderOverview, providers: ({provider}) => renderProviderStatus(provider),
    keys: renderKeys,
  };
  renderers[page](await request("/workspace"));
}

function bindDialog(name, form, action, reset = () => {}) {
  const dialog = find(`#${name}-dialog`);
  const cancel = find(`#cancel-${name}`);
  const output = find(`#${name}-message`);
  find(`#open-${name}`).addEventListener("click", () => dialog.showModal());
  cancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", (event) => {
    if (cancel.disabled) event.preventDefault();
  });
  dialog.addEventListener("close", () => {
    form.reset();
    reset();
    message(output);
  });
  onForm(form, async (fields) => {
    cancel.disabled = true;
    try {
      await action(fields);
      dialog.close();
    } finally {
      cancel.disabled = false;
    }
  }, output);
}

function bindOpenRouter() {
  const reveal = find("[data-show]");
  const password = find("#provider-key");
  function setVisible(visible) {
    password.type = visible ? "text" : "password";
    reveal.textContent = visible ? "Hide" : "Show";
    reveal.setAttribute("aria-pressed", String(visible));
  }
  reveal.addEventListener("click", () => setVisible(password.type === "password"));
  bindDialog("provider", find("#provider-form"), async (fields) => {
    await request("/provider", "PUT", fields);
    renderProviderStatus(true);
    message(find("#console-message"), "OpenRouter key saved.", "success");
  }, () => setVisible(false));
  bindDialog("model", find("#provider-model-form"), async (fields) => {
    await request("/providers/openrouter/models", "POST", fields);
    await refresh();
    message(find("#console-message"), "Model added.", "success");
  });
}

function bindKeys() {
  onForm(find("#key-form"), async (fields, form) => {
    const created = await request("/keys", "POST", fields);
    const key = find("#created-key");
    key.value = created.key;
    find("#secret-box").hidden = false;
    form.reset();
    await refresh();
    key.focus();
    key.select();
  });
  find("#copy-key").addEventListener("click", (event) => perform(event.currentTarget, async () => {
    await navigator.clipboard.writeText(find("#created-key").value);
    message(find("#console-message"), "Gateway key copied.", "success");
  }));
  find("#dismiss-key").addEventListener("click", () => {
    clearCreatedKey();
    find("#key-name").focus();
  });
}

const loginForm = find("#login-form");
if (loginForm) {
  onForm(loginForm, async (fields, form) => {
    await request("/login", "POST", fields);
    location.replace(form.dataset.destination);
  }, find("#login-message"));
} else {
  const binders = {openrouter: bindOpenRouter, keys: bindKeys};
  binders[page]?.();
  find("#logout").addEventListener("click", (event) => perform(event.currentTarget, async () => {
    await request("/logout", "POST");
    location.replace("/login");
  }));
  const menu = find(".menu-toggle");
  const sidebar = find("#sidebar");
  function toggleMenu(open) {
    menu.setAttribute("aria-expanded", String(open));
    sidebar.classList.toggle("open", open);
    if (open) sidebar.querySelector('[aria-current="page"]').focus();
    else menu.focus();
  }
  menu.addEventListener("click", () => toggleMenu(menu.getAttribute("aria-expanded") !== "true"));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !event.target.closest("dialog") && menu.getAttribute("aria-expanded") === "true") {
      toggleMenu(false);
    }
  });
  refresh().catch((error) => showError(find("#console-message"), error));
}
