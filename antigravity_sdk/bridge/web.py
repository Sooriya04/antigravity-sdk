from __future__ import annotations

CHAT_HTML = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Antigravity Headless Chat 🦇</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            brand: {
              50: '#f5f3ff',
              500: '#8b5cf6',
              600: '#7c3aed',
              700: '#6d28d9',
              900: '#4c1d95',
            },
            darkBg: '#090d16',
            darkCard: '#131b2e',
            darkInput: '#1b243b',
          }
        }
      }
    }
  </script>
  <style>
    /* Custom scrollbars */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #090d16; }
    ::-webkit-scrollbar-thumb { background: #273554; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #3b4e78; }

    /* Markdown styling */
    .prose pre { background: #0d121f !important; padding: 1rem; border-radius: 0.5rem; border: 1px solid #1e293b; }
    .prose code { color: #38bdf8; font-family: monospace; }
    .prose p { margin-bottom: 0.75rem; }
    .prose p:last-child { margin-bottom: 0; }
    .prose ul, .prose ol { margin-left: 1.5rem; margin-bottom: 0.75rem; }
    .prose li { list-style-type: disc; }

    .cursor-blink::after {
      content: '▋';
      display: inline-block;
      vertical-align: middle;
      color: #a855f7;
      animation: blink 1s step-end infinite;
    }
    @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
  </style>
</head>
<body class="bg-darkBg text-slate-100 flex flex-col h-screen font-sans selection:bg-brand-600 selection:text-white">

  <!-- Header -->
  <header class="bg-darkCard/80 backdrop-blur border-b border-slate-800 px-6 py-3.5 flex items-center justify-between shadow-lg z-10">
    <div class="flex items-center space-x-3">
      <div class="w-9 h-9 rounded-xl bg-gradient-to-tr from-brand-600 to-indigo-500 flex items-center justify-center shadow-md shadow-brand-500/20 text-lg">
        🦇
      </div>
      <div>
        <h1 class="font-bold text-base tracking-wide flex items-center gap-2">
          Antigravity Bridge
          <span class="text-[10px] font-mono uppercase bg-brand-500/10 text-brand-400 border border-brand-500/20 px-2 py-0.5 rounded-full">Headless SDK</span>
        </h1>
        <p class="text-xs text-slate-400 font-mono" id="convDisplay">Session: initial</p>
      </div>
    </div>

    <!-- Controls -->
    <div class="flex items-center space-x-4">
      <div class="flex items-center space-x-2">
        <label for="modelSelect" class="text-xs text-slate-400">Model:</label>
        <select id="modelSelect" class="bg-darkInput border border-slate-700 text-xs rounded-lg px-3 py-1.5 focus:outline-none focus:border-brand-500 text-slate-200">
          <option value="gemini-3.8-flash-high" selected>Gemini 3.8 Flash (High)</option>
          <option value="gemini-3.8-flash-medium">Gemini 3.8 Flash (Medium)</option>
          <option value="claude-sonnet-4-6">Claude Sonnet 4.6</option>
          <option value="claude-opus-4-6-thinking">Claude Opus 4.6 (Thinking)</option>
          <option value="gpt-oss-120b-medium">GPT-OSS 120B</option>
        </select>
      </div>

      <button id="newChatBtn" class="flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs px-3 py-1.5 rounded-lg border border-slate-700 transition">
        <span>✨</span> New Chat
      </button>

      <div class="flex items-center gap-2 text-xs font-mono text-emerald-400 bg-emerald-500/10 px-2.5 py-1 rounded-full border border-emerald-500/20">
        <span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
        Live
      </div>
    </div>
  </header>

  <!-- Message Container -->
  <main id="chatContainer" class="flex-1 overflow-y-auto p-4 sm:p-6 space-y-6 max-w-4xl w-full mx-auto">
    <!-- Welcome card -->
    <div id="welcomeCard" class="bg-darkCard/60 border border-slate-800 rounded-2xl p-6 text-center space-y-3 mt-8">
      <div class="text-3xl">✨🦇✨</div>
      <h2 class="text-lg font-semibold text-slate-200">Welcome to Antigravity Headless</h2>
      <p class="text-xs text-slate-400 max-w-md mx-auto leading-relaxed">
        Direct bridge to your local Antigravity CLI agent. Supports stateful multi-turn chats, real-time token streaming, and autonomous tool executions.
      </p>
      <div class="flex justify-center gap-2 pt-2">
        <button class="suggestion-btn text-xs bg-slate-800/80 hover:bg-slate-700 border border-slate-700/80 rounded-lg px-3 py-1.5 text-slate-300 transition">
          "Check system memory & disk"
        </button>
        <button class="suggestion-btn text-xs bg-slate-800/80 hover:bg-slate-700 border border-slate-700/80 rounded-lg px-3 py-1.5 text-slate-300 transition">
          "Explain fast Fourier transform"
        </button>
        <button class="suggestion-btn text-xs bg-slate-800/80 hover:bg-slate-700 border border-slate-700/80 rounded-lg px-3 py-1.5 text-slate-300 transition">
          "Write a quick Python microbenchmark"
        </button>
      </div>
    </div>
  </main>

  <!-- Input Area -->
  <footer class="p-4 bg-darkBg border-t border-slate-800/80 max-w-4xl w-full mx-auto">
    <div class="relative bg-darkCard border border-slate-700 rounded-2xl shadow-2xl focus-within:border-brand-500 transition-colors">
      <textarea
        id="userInput"
        rows="2"
        placeholder="Type a message or instruction... (Enter to send, Shift+Enter for newline)"
        class="w-full bg-transparent p-4 pr-24 text-sm text-slate-100 placeholder-slate-500 resize-none focus:outline-none"
      ></textarea>

      <div class="absolute right-3 bottom-3 flex items-center space-x-2">
        <button
          id="sendBtn"
          class="bg-brand-600 hover:bg-brand-500 disabled:opacity-50 disabled:hover:bg-brand-600 text-white p-2.5 rounded-xl transition shadow-md shadow-brand-600/30 flex items-center justify-center"
        >
          <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"></path>
          </svg>
        </button>
      </div>
    </div>
    <div class="text-[11px] text-slate-500 text-center mt-2 font-mono">
      Connected to Antigravity CLI Bridge • Streaming via Server-Sent Events (SSE)
    </div>
  </footer>

  <script>
    let conversationId = "conv-" + Math.random().toString(36).substring(2, 10);
    const messages = [];

    const chatContainer = document.getElementById('chatContainer');
    const userInput = document.getElementById('userInput');
    const sendBtn = document.getElementById('sendBtn');
    const modelSelect = document.getElementById('modelSelect');
    const newChatBtn = document.getElementById('newChatBtn');
    const convDisplay = document.getElementById('convDisplay');
    const welcomeCard = document.getElementById('welcomeCard');

    convDisplay.textContent = `Session: ${conversationId}`;

    function scrollToBottom() {
      chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    newChatBtn.addEventListener('click', () => {
      conversationId = "conv-" + Math.random().toString(36).substring(2, 10);
      convDisplay.textContent = `Session: ${conversationId}`;
      messages.length = 0;
      chatContainer.innerHTML = '';
      chatContainer.appendChild(welcomeCard);
      attachSuggestions();
    });

    function attachSuggestions() {
      document.querySelectorAll('.suggestion-btn').forEach(btn => {
        btn.onclick = () => {
          userInput.value = btn.innerText.replace(/"/g, '').trim();
          handleSend();
        };
      });
    }
    attachSuggestions();

    // Auto-resize textarea
    userInput.addEventListener('input', () => {
      userInput.style.height = 'auto';
      userInput.style.height = Math.min(userInput.scrollHeight, 180) + 'px';
    });

    userInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    });

    sendBtn.addEventListener('click', handleSend);

    function appendMessage(role, content = "") {
      if (welcomeCard && welcomeCard.parentElement === chatContainer) {
        chatContainer.removeChild(welcomeCard);
      }

      const msgDiv = document.createElement('div');
      msgDiv.className = `flex gap-3 ${role === 'user' ? 'justify-end' : 'justify-start'}`;

      if (role === 'user') {
        msgDiv.innerHTML = `
          <div class="max-w-[80%] bg-brand-600 text-white rounded-2xl rounded-tr-sm px-4 py-3 shadow-md text-sm whitespace-pre-wrap leading-relaxed">
            ${escapeHtml(content)}
          </div>
        `;
      } else {
        msgDiv.innerHTML = `
          <div class="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center text-sm shadow flex-shrink-0 mt-1">
            🦇
          </div>
          <div class="flex-1 max-w-[85%] bg-darkCard border border-slate-800 rounded-2xl rounded-tl-sm px-5 py-3.5 shadow-md">
            <div class="flex items-center justify-between pb-1.5 mb-2 border-b border-slate-800/80 text-[11px] text-slate-400 font-mono">
              <span>Antigravity</span>
              <span class="text-brand-400 font-semibold">${modelSelect.value}</span>
            </div>
            <div class="tools-container space-y-2 mb-2"></div>
            <div class="content prose text-sm text-slate-200 leading-relaxed cursor-blink"></div>
          </div>
        `;
      }

      chatContainer.appendChild(msgDiv);
      scrollToBottom();
      return msgDiv;
    }

    function escapeHtml(str) {
      return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    async function handleSend() {
      const text = userInput.value.trim();
      if (!text || sendBtn.disabled) return;

      userInput.value = '';
      userInput.style.height = 'auto';
      sendBtn.disabled = true;

      // Add user message
      messages.push({ role: 'user', content: text });
      appendMessage('user', text);

      // Create assistant container
      const assistantNode = appendMessage('assistant');
      const contentEl = assistantNode.querySelector('.content');
      const toolsContainer = assistantNode.querySelector('.tools-container');

      let accumulated = "";

      try {
        const response = await fetch('/v1/chat/completions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Conversation-Id': conversationId,
          },
          body: JSON.stringify({
            model: modelSelect.value,
            messages: messages,
            stream: true,
            user: conversationId,
          })
        });

        if (!response.ok) {
          throw new Error(`HTTP ${response.status}: ${await response.text()}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\\n');
          buffer = lines.pop(); // keep last incomplete line

          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed || !trimmed.startsWith('data:')) continue;
            const dataStr = trimmed.slice(5).trim();

            if (dataStr === '[DONE]') {
              break;
            }

            try {
              const parsed = JSON.parse(dataStr);
              const delta = parsed.choices?.[0]?.delta?.content;
              if (delta) {
                accumulated += delta;
                contentEl.innerHTML = marked.parse(accumulated);
                scrollToBottom();
              }
            } catch (err) {
              // ignore parse errors on partial chunks
            }
          }
        }

        contentEl.classList.remove('cursor-blink');
        messages.push({ role: 'assistant', content: accumulated });

      } catch (err) {
        contentEl.classList.remove('cursor-blink');
        contentEl.innerHTML += `<div class="text-rose-400 font-mono text-xs mt-2 bg-rose-500/10 p-2.5 rounded-lg border border-rose-500/20">❌ Error: ${escapeHtml(err.message)}</div>`;
      } finally {
        sendBtn.disabled = false;
        userInput.focus();
        scrollToBottom();
      }
    }
  </script>
</body>
</html>
"""
