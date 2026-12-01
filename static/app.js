const form = document.querySelector('#ask-form');
const input = document.querySelector('#question');
const messages = document.querySelector('#messages');
const status = document.querySelector('#status');
const newChatButton = document.querySelector('#new-chat');
const themeToggle = document.querySelector('#theme-toggle');
const themeLabel = document.querySelector('#theme-label');
const STREAM_CHAR_DELAY_MS = 40;
let chatGeneration = 0;
let activeRequest = null;

async function checkHealth() {
  try {
    const response = await fetch('/api/health');
    const data = await response.json();
    status.textContent = data.index_loaded ? 'Index ready' : 'Index unavailable';
    status.className = data.index_loaded ? 'status ready' : 'status';
  } catch (_) {
    status.textContent = 'Server unavailable';
  }
}

function addMessage(text, role, sources = [], usage = null) {
  const article = document.createElement('article');
  article.className = `message ${role}`;
  if (role === 'assistant') {
    renderAssistantMarkdown(article, text);
  } else {
    article.textContent = text;
  }

  appendMessageDetails(article, sources, usage);
  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
  return article;
}

function appendMessageDetails(article, sources, usage, timing = null) {
  if (sources.length) {
    const list = document.createElement('div');
    list.className = 'sources';
    list.textContent = 'Sources: ';
    sources.forEach((source, index) => {
      const sourceText = `${source.filename}, p. ${source.page}, ${source.section}`;
      list.append(document.createTextNode(index ? ' • ' : ''));
      const span = document.createElement('span');
      span.textContent = sourceText;
      list.append(span);
    });
    article.append(list);
  }

  if (usage && usage.total_tokens > 0) {
    const usageDiv = document.createElement('div');
    usageDiv.className = 'usage';
    usageDiv.textContent = `Tokens — Prompt: ${usage.prompt_tokens}, Completion: ${usage.completion_tokens}, Total: ${usage.total_tokens}`;

    if (timing) {
      const formatLatency = (milliseconds) => milliseconds >= 1000
        ? `${(milliseconds / 1000).toFixed(2)}s`
        : `${milliseconds}ms`;
      const timingSpan = document.createElement('span');
      timingSpan.className = 'timing';
      timingSpan.textContent = `  •  ${formatLatency(timing.total_response_time)}`;
      usageDiv.append(timingSpan);
    }

    article.append(usageDiv);
  } else if (timing) {
    const formatLatency = (milliseconds) => milliseconds >= 1000
      ? `${(milliseconds / 1000).toFixed(2)}s`
      : `${milliseconds}ms`;
    const timingDiv = document.createElement('div');
    timingDiv.className = 'timing standalone';
    timingDiv.textContent = formatLatency(timing.total_response_time);
    article.append(timingDiv);
  }
}

async function readSseEvents(response, onEvent) {
  if (!response.body) {
    throw new Error('Streaming is not supported by this browser.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const processFrame = async (frame) => {
    const data = frame
      .split('\n')
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n');
    if (data) await onEvent(JSON.parse(data));
  };

  while (true) {
    const {value, done} = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
    let frameEnd = buffer.indexOf('\n\n');
    while (frameEnd !== -1) {
      await processFrame(buffer.slice(0, frameEnd).replace(/\r$/, ''));
      buffer = buffer.slice(frameEnd + 2);
      frameEnd = buffer.indexOf('\n\n');
    }
    if (done) break;
  }

  if (buffer.trim()) await processFrame(buffer);
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;

  const requestGeneration = chatGeneration;
  const requestStartedAt = performance.now();
  let totalResponseMs = null;
  addMessage(question, 'user');
  input.value = '';
  const button = form.querySelector('button');
  const controller = new AbortController();
  activeRequest = controller;
  button.disabled = true;
  button.textContent = 'Asking…';
  let answerArticle = null;
  let streamedAnswer = '';
  let sources = [];
  let usage = null;
  let pendingCharacters = [];
  let nextCharacter = 0;
  let streamFinished = false;
  let typewriter;

  try {
    const response = await fetch('/api/ask/stream', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question}),
      signal: controller.signal
    });
    if (!response.ok) {
      const data = await response.json();
      const detail = Array.isArray(data.detail)
        ? data.detail.map(error => error.msg).join(', ')
        : (typeof data.detail === 'string' ? data.detail : 'Request failed');
      throw new Error(detail);
    }
    answerArticle = document.createElement('article');
    answerArticle.className = 'message assistant';
    messages.append(answerArticle);

    typewriter = (async () => {
      while (requestGeneration === chatGeneration) {
        if (nextCharacter < pendingCharacters.length) {
          streamedAnswer += pendingCharacters[nextCharacter];
          nextCharacter += 1;
          answerArticle.textContent = streamedAnswer;
          messages.scrollTop = messages.scrollHeight;
          await new Promise((resolve) => setTimeout(resolve, STREAM_CHAR_DELAY_MS));
        } else if (streamFinished) {
          return;
        } else {
          await new Promise((resolve) => setTimeout(resolve, STREAM_CHAR_DELAY_MS));
        }
      }
    })();

    await readSseEvents(response, (eventData) => {
      if (requestGeneration !== chatGeneration) return;
      if (eventData.type === 'metadata') {
        sources = eventData.sources || [];
      } else if (eventData.type === 'token') {
        pendingCharacters.push(...Array.from(eventData.text || ''));
      } else if (eventData.type === 'usage') {
        usage = eventData.usage || null;
      } else if (eventData.type === 'error') {
        throw new Error(eventData.message || 'The answer stream failed.');
      }
    });
    streamFinished = true;
    totalResponseMs = performance.now() - requestStartedAt;
    await typewriter;

    if (requestGeneration === chatGeneration) {
      const timing = {
        total_response_time: Math.round(totalResponseMs ?? performance.now() - requestStartedAt),
      };
      answerArticle.replaceChildren();
      renderAssistantMarkdown(answerArticle, streamedAnswer);
      appendMessageDetails(answerArticle, sources, usage, timing);
      messages.scrollTop = messages.scrollHeight;
    }
  } catch (error) {
    streamFinished = true;
    if (typewriter) await typewriter;
    if (error.name !== 'AbortError' && requestGeneration === chatGeneration) {
      if (answerArticle && !streamedAnswer) answerArticle.remove();
      addMessage(error.message, 'assistant');
    }
  } finally {
    if (requestGeneration === chatGeneration) {
      activeRequest = null;
      button.disabled = false;
      button.textContent = 'Ask';
    }
  }
});

newChatButton.addEventListener('click', () => {
  chatGeneration += 1;
  if (activeRequest) {
    activeRequest.abort();
    activeRequest = null;
  }

  messages.replaceChildren();
  const welcome = document.createElement('article');
  welcome.className = 'message assistant';
  welcome.textContent = 'Ask a question about the indexed HR policies.';
  messages.append(welcome);
  input.value = '';

  const askButton = form.querySelector('button');
  askButton.disabled = false;
  askButton.textContent = 'Ask';
  input.focus();
});

function appendInlineMarkdown(container, text) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  parts.forEach((part) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      const strong = document.createElement('strong');
      strong.textContent = part.slice(2, -2);
      container.append(strong);
    } else {
      container.append(document.createTextNode(part));
    }
  });
}

function renderAssistantMarkdown(container, markdown) {
  const lines = markdown.replace(/\r/g, '').split('\n');
  let paragraph = [];
  let list = null;
  let orderedCounter = 0;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const p = document.createElement('p');
    appendInlineMarkdown(p, paragraph.join(' ').trim());
    container.append(p);
    paragraph = [];
  };

  const flushList = () => {
    if (list) {
      container.append(list);
      list = null;
    }
    orderedCounter = 0;
  };

  lines.forEach((line) => {
    const trimmed = line.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      return;
    }

    const heading = trimmed.match(/^#{1,3}\s+(.+)$/);
    if (heading) {
      flushParagraph();
      flushList();
      const h = document.createElement('h3');
      appendInlineMarkdown(h, heading[1]);
      container.append(h);
      return;
    }

    const bullet = trimmed.match(/^[-*]\s+(.+)$/);
    if (bullet) {
      flushParagraph();
      if (!list || list.tagName !== 'UL') {
        flushList();
        list = document.createElement('ul');
      }
      const li = document.createElement('li');
      appendInlineMarkdown(li, bullet[1]);
      list.append(li);
      return;
    }

    const numbered = trimmed.match(/^\d+[.)]\s+(.+)$/);
    if (numbered) {
      flushParagraph();
      if (!list || list.tagName !== 'OL') {
        flushList();
        list = document.createElement('ol');
      }
      const li = document.createElement('li');
      const sourceNumber = Number(trimmed.match(/^([0-9]+)[.)]/)[1]);
      orderedCounter = orderedCounter === 0 ? sourceNumber : orderedCounter + 1;
      li.value = orderedCounter;
      appendInlineMarkdown(li, numbered[1]);
      list.append(li);
      return;
    }

    flushList();
    paragraph.push(trimmed);
  });

  flushParagraph();
  flushList();
}

function activeTheme() {
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
}

function updateThemeControl(theme) {
  const dark = theme === 'dark';
  themeToggle.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
  themeToggle.setAttribute('aria-pressed', dark ? 'true' : 'false');
  themeToggle.title = dark ? 'Switch to light mode' : 'Switch to dark mode';
  themeLabel.textContent = dark ? 'Light' : 'Dark';
}

updateThemeControl(activeTheme());

themeToggle.addEventListener('click', () => {
  const theme = activeTheme() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem('hr-bot-theme', theme); } catch (_) {}
  updateThemeControl(theme);
});

const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
const handleSystemTheme = (event) => {
  let saved = null;
  try { saved = localStorage.getItem('hr-bot-theme'); } catch (_) {}
  if (saved === null) {
    const theme = event.matches ? 'dark' : 'light';
    document.documentElement.dataset.theme = theme;
    updateThemeControl(theme);
  }
};
if (typeof systemTheme.addEventListener === 'function') {
  systemTheme.addEventListener('change', handleSystemTheme);
} else if (typeof systemTheme.addListener === 'function') {
  systemTheme.addListener(handleSystemTheme);
}

checkHealth();
