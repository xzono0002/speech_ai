import librosa
import numpy as np
import whisper

def extract_audio_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    duration = librosa.get_duration(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    avg_mfcc = np.mean(mfcc, axis=1).tolist()
    
    return{
        "sample_rate": sr,
        "duration_sec": duration,
        "mfcc_avg": avg_mfcc
    }
    
def transcribe_audio(file_path):
    model = whisper.load_model("medium")
    result = model.transcribe(file_path)
    return{
        "text": result["text"],
        "segments": result["segments"],
        "language": result["language"]
    }