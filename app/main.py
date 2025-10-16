from fastapi import FastAPI, UploadFile, File
from app.utils import extract_audio_features, transcribe_audio
import tempfile

app = FastAPI()

@app.get("/")
def root():
    return{"message": "Pronounciation API running"}

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
        temp.write(await file.read())
        temp_path = temp.name
        
    features = extract_audio_features(temp_path)
    transcription = transcribe_audio(temp_path)
    
    return{"status": "success", "features": features, "transcription": transcription}