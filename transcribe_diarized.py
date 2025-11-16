import os
import sys
from pathlib import Path

import assemblyai as aai


def format_time(seconds: float) -> str:
    """
    Convert seconds (float) to [HH:MM:SS] string.
    """
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def transcribe_with_diarization(audio_path: Path) -> None:
    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ASSEMBLYAI_API_KEY is not set.\n"
            'Run this in your terminal first:\n'
            '  export ASSEMBLYAI_API_KEY="your_real_key_here"'
        )

    # Configure SDK
    aai.settings.api_key = api_key

    print(f"Transcribing with speaker labels: {audio_path}")

    # Enable speaker diarization
    config = aai.TranscriptionConfig(
        speaker_labels=True,   # this turns on diarization
    )

    transcriber = aai.Transcriber(config=config)

    # You can pass a local file path directly
    transcript = transcriber.transcribe(str(audio_path))

    if transcript.status == aai.TranscriptStatus.error:
        print(f"Transcription failed: {transcript.error}")
        return

    # transcript.utterances is a list of segments with speaker + timestamps
    # times are in milliseconds
    output_path = audio_path.with_suffix(".speaker.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for utt in transcript.utterances:
            start = format_time(utt.start / 1000.0)
            end = format_time(utt.end / 1000.0)
            speaker = f"SPEAKER_{utt.speaker}"
            text = utt.text.strip()
            f.write(f"{speaker} [{start} - {end}]:\n{text}\n\n")

    print(f"Speaker-labelled transcript written to: {output_path}")


def main():
    # Use argument if given, fallback to default file
    if len(sys.argv) >= 2:
        audio_path = Path(sys.argv[1])
    else:
        audio_path = Path("supervisor_meeting.aac")

    if not audio_path.exists():
        print(f"File not found: {audio_path.resolve()}")
        sys.exit(1)

    transcribe_with_diarization(audio_path)


if __name__ == "__main__":
    main()
