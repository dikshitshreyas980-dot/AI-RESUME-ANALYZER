import io
import re
import PyPDF2
import docx
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Try loading the spacy model; gracefully fallback if not found
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Spacy model 'en_core_web_sm' not found. Please run: python -m spacy download en_core_web_sm")
    nlp = None

def extract_text_from_file(file_stream, file_name):
    """
    Extracts text from a given file stream (PDF or DOCX).
    """
    text = ""
    file_name_lower = file_name.lower()
    
    try:
        if file_name_lower.endswith('.pdf'):
            reader = PyPDF2.PdfReader(file_stream)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
        elif file_name_lower.endswith('.docx'):
            doc = docx.Document(file_stream)
            for para in doc.paragraphs:
                text += para.text + " "
        else:
            print(f"Unsupported file format: {file_name}")
    except Exception as e:
        print(f"Error reading file {file_name}: {e}")
        
    return clean_text(text)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_skills(text, predefined_skills=None):
    if predefined_skills is None:
        predefined_skills = ["python", "java", "c++", "javascript", "react", "html", "css",
                             "sql", "machine learning", "data analysis", "aws", "docker", 
                             "kubernetes", "git", "nlp", "flask", "django", "spacy", "nodejs", "typescript"]
    
    extracted = set()
    cleaned_text = clean_text(text)
    
    for skill in predefined_skills:
        if re.search(r'\b' + re.escape(skill) + r'\b', cleaned_text):
            extracted.add(skill)
            
    if nlp:
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ in ["ORG", "PRODUCT"] and len(ent.text) > 2:
                extracted.add(ent.text.lower())
                
    return list(extracted)

def calculate_ats_score(resume_text, job_description):
    if not resume_text or not job_description:
        return 0.0

    documents = [resume_text, job_description]
    vectorizer = TfidfVectorizer(stop_words='english')
    
    try:
        tfidf_matrix = vectorizer.fit_transform(documents)
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
        score = round(similarity[0][0] * 100, 2)
        return score
    except ValueError:
        return 0.0

def calculate_readability(text):
    if not text: return 0
    words = text.split()
    if not words: return 0
    word_lengths = [len(w) for w in words]
    avg_word_length = sum(word_lengths) / len(words)
    score = min(100, max(0, (avg_word_length - 4) / 4 * 100))
    return round(score, 2)

def calculate_action_verbs_score(text):
    if not nlp or not text: return 0
    doc = nlp(text)
    verbs = [token.lemma_ for token in doc if token.pos_ == "VERB"]
    verb_count = len(set(verbs))
    score = min(100, (verb_count / 15) * 100)
    return round(score, 2)

def determine_smart_recommendation(ats_score, verb_score, skill_ratio):
    avg_score = (ats_score * 0.5) + (skill_ratio * 0.3) + (verb_score * 0.2)
    
    if avg_score >= 70 and ats_score >= 60:
        return "Highly Suitable", "green"
    elif avg_score >= 45:
        return "Moderately Suitable", "yellow"
    else:
        return "Not Suitable", "red"

def generate_insights(ats_score, matched_skills, missing_skills, verb_score, readability_score):
    strengths = []
    weaknesses = []
    
    # Strengths
    if ats_score > 70:
        strengths.append(f"Excellent semantic match with the job description (ATS Score: {ats_score}%).")
    if len(matched_skills) > 4:
        strengths.append(f"Strong overlap with core required technologies ({len(matched_skills)} matched skills).")
    if verb_score > 80:
        strengths.append("High use of proactive action verbs indicates strong leadership/involvement.")
    if readability_score > 70:
        strengths.append("Good vocabulary depth and technical terminology used.")
        
    if not strengths:
        strengths.append("Standard formatting and baseline keyword present.")

    # Weaknesses & Suggestions
    if ats_score < 50:
        weaknesses.append("Significant semantic gap with job description keywords.")
    if len(missing_skills) > 3:
        weaknesses.append(f"Missing {len(missing_skills)} key skills mentioned in the job description.")
    if verb_score < 40:
        weaknesses.append("Passive language detected. Consider using stronger action verbs (e.g., 'developed', 'led').")
        
    if not weaknesses:
        weaknesses.append("No major weaknesses detected. Minor keyword optimization could push to 100%.")
        
    # AI Summary
    summary = ""
    if ats_score >= 75:
        summary = "This candidate demonstrates a strong alignment with the core responsibilities and technical requirements of the role. Their experience heavily correlates with the provided job description."
    elif ats_score >= 45:
        summary = "This candidate shows potential but lacks some direct keyword matches. They possess foundational skills but may require training on missing tools."
    else:
        summary = "This candidate lacks significant alignment with the job description. The resume is missing critical technical keywords and domain terminology required for the role."

    return summary, strengths, weaknesses

def analyze_resume(resume_stream, file_name, job_description):
    text = extract_text_from_file(resume_stream, file_name)
    if not text:
        return {
            "fileName": file_name,
            "error": "Could not extract text from file."
        }

    job_desc_cleaned = clean_text(job_description)
    
    ats_score = calculate_ats_score(text, job_desc_cleaned)
    resume_skills = extract_skills(text)
    job_skills = extract_skills(job_desc_cleaned)
    
    matched_skills = list(set(resume_skills) & set(job_skills))
    missing_skills = list(set(job_skills) - set(resume_skills))
    
    readability_score = calculate_readability(text)
    verb_score = calculate_action_verbs_score(text)
    
    skill_ratio = 0
    if (len(matched_skills) + len(missing_skills)) > 0:
        skill_ratio = (len(matched_skills) / (len(matched_skills) + len(missing_skills))) * 100
        
    recommendation, rec_color = determine_smart_recommendation(ats_score, verb_score, skill_ratio)
    summary, strengths, weaknesses = generate_insights(ats_score, matched_skills, missing_skills, verb_score, readability_score)

    return {
        "fileName": file_name,
        "atsScore": ats_score,
        "readabilityScore": readability_score,
        "verbScore": verb_score,
        "skillsDetected": resume_skills,
        "matchedSkills": matched_skills,
        "missingSkills": missing_skills,
        "suggestion": summary, # legacy variable
        "recommendation": recommendation,
        "recColor": rec_color,
        "aiSummary": summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "skillRatio": round(skill_ratio, 2)
    }
