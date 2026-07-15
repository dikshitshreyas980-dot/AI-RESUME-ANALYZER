from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from analyzer import analyze_resume

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    job_description = request.form.get('job_description', '')
    
    if 'resumes' not in request.files:
        return jsonify({'error': 'No resumes uploaded'}), 400
        
    files = request.files.getlist('resumes')
    
    if len(files) == 0:
         return jsonify({'error': 'No files selected'}), 400
         
    if len(files) > 5:
         return jsonify({'error': 'Maximum 5 resumes allowed'}), 400

    results = []
    
    for file in files:
        if file and (file.filename.lower().endswith('.pdf') or file.filename.lower().endswith('.docx')):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Analyze resume logic
            with open(filepath, 'rb') as f:
                analysis = analyze_resume(f, filename, job_description)
                results.append(analysis)
                
            # Optional: remove file after parsing to save space
            try:
                os.remove(filepath)
            except Exception as e:
                print(f"Error removing {filepath}: {e}")

    # sort results by ats score descending
    results.sort(key=lambda x: x.get('atsScore', 0), reverse=True)
                
    return jsonify({'results': results})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
