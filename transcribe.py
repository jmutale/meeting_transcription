import whisper
import sys
from pathlib import Path

def main():
    if len(sys.argv) != 2:
        print("Usage: python transcribe.py <audio_file>")
        sys.exit(1)

    audio_path = Path("/Users/jacob.mutale/Documents/trascription/Tuesday at 14-24 PhD supervisor meeting.aac")

    if not audio_path.exists():
        print(f"File not found: {audio_path}")
        sys.exit(1)

    print("Loading Whisper model...")
    model = whisper.load_model("large")

    print(f"Transcribing audio file: {audio_path}")
    result = model.transcribe(str(audio_path))

    output_path = audio_path.with_suffix('.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(result['text'])

    print(f"Done! Transcription saved to: {output_path}")

if __name__ == "__main__":
    main()
   