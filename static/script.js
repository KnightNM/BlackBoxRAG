document.addEventListener('DOMContentLoaded', () => {
    const researchForm = document.getElementById('research-form');
    const topicInput = document.getElementById('topic-input');
    const researchStatus = document.getElementById('research-status');
    const chatSection = document.getElementById('chat-section');
    const chatLog = document.getElementById('chat-log');
    const chatForm = document.getElementById('chat-form');
    const questionInput = document.getElementById('question-input');

    let currentTopic = '';

    researchForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const topic = topicInput.value.trim();
        if (!topic) return;

        currentTopic = topic;
        researchStatus.textContent = `Researching "${topic}"... This may take a moment.`;
        chatSection.classList.add('hidden');
        chatLog.innerHTML = '';

        try {
            const response = await fetch('/research', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ topic }),
            });

            const result = await response.json();

            if (response.ok) {
                researchStatus.textContent = result.message;
                chatSection.classList.remove('hidden');
            } else {
                researchStatus.textContent = `Error: ${result.error}`;
            }
        } catch (error) {
            researchStatus.textContent = 'An unexpected error occurred.';
            console.error('Research error:', error);
        }
    });

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const question = questionInput.value.trim();
        if (!question) return;

        appendMessage('user', question);
        questionInput.value = '';

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, topic: currentTopic }),
            });

            const result = await response.json();

            if (response.ok) {
                appendMessage('bot', result.response, result.file);
            } else {
                appendMessage('bot', `Error: ${result.error}`);
            }
        } catch (error) {
            appendMessage('bot', 'An unexpected error occurred.');
            console.error('Chat error:', error);
        }
    });

    function appendMessage(sender, text, file = null) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender);

        const contentDiv = document.createElement('div');
        contentDiv.classList.add('content');

        // Sanitize text before adding to innerHTML
        const sanitizedText = text.replace(/</g, "&lt;").replace(/>/g, "&gt;");
        contentDiv.innerHTML = sanitizedText.replace(/\n/g, '<br>');

        if (file) {
            const downloadLink = document.createElement('a');
            downloadLink.href = `/download/${file}`;
            downloadLink.textContent = `Download ${file}`;
            downloadLink.target = '_blank';
            contentDiv.appendChild(document.createElement('br'));
            contentDiv.appendChild(downloadLink);
        }

        messageDiv.appendChild(contentDiv);
        chatLog.appendChild(messageDiv);
        chatLog.scrollTop = chatLog.scrollHeight;
    }
});
