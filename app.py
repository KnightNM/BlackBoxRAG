from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import rag_core
import re

app = Flask(__name__)

DOWNLOADS_DIR = 'downloads'
if not os.path.exists(DOWNLOADS_DIR):
    os.makedirs(DOWNLOADS_DIR)

def get_collection_name(topic):
    """Create a safe collection name from a topic."""
    return re.sub(r'[^a-zA-Z0-9_-]', '', topic.lower().replace(' ', '_'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/research', methods=['POST'])
def research():
    data = request.get_json()
    if not data or 'topic' not in data:
        return jsonify({"error": "Topic is required."}), 400

    topic = data['topic']
    collection_name = get_collection_name(topic)

    try:
        chunks = rag_core.research_and_scrape(topic)
        if not chunks:
            return jsonify({"message": "Could not find any information for the given topic."})

        rag_core.build_vector_store(chunks, collection_name=collection_name)
        return jsonify({"message": f"Research on '{topic}' completed successfully. You can now ask questions."})
    except Exception as e:
        return jsonify({"error": f"An error occurred during research: {e}"}), 500

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    if not data or 'question' not in data or 'topic' not in data:
        return jsonify({"error": "Question and topic are required."}), 400

    question = data['question']
    topic = data['topic']
    collection_name = get_collection_name(topic)

    try:
        result = rag_core.generate_response(question, collection_name=collection_name)
        if 'error' in result:
             return jsonify(result), 500
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"An error occurred during chat: {e}"}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(DOWNLOADS_DIR, filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
