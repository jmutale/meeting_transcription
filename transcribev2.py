import os
import sys
from pathlib import Path


import whisper
import pvfalcon
def load_diarization_engine():
    """
    Load Falcon speaker diarization engine using Picovoice AccessKey.
    """
    access_key = os.getenv("FALCON_ACCESS_KEY")
    if not access_key:
        raise RuntimeError(
            "FALCON_ACCESS_KEY environment variable is not set.\n"
            "Run this in your VS Code terminal:\n"
            '  export FALCON_ACCESS_KEY="your_access_key_here"'
        )

    print("Loading Falcon diarization engine...")
    engine = pvfalcon.create(access_key=access_key)
    return engine




def diarize_speakers(audio_path, engine):
    """
    Run Falcon speaker diarization and return a list of segments:
    [{start, end, speaker}, ...]
    """
    print("Running speaker diarization (Falcon)...")
    segments = engine.process_file(str(audio_path))

    results = []
    for seg in segments:
        results.append(
            {
                "start": float(seg.start_sec),
                "end": float(seg.end_sec),
                # Tag as SPEAKER_00, SPEAKER_01, etc.
                "speaker": f"SPEAKER_{int(seg.speaker_tag):02d}",
            }
        )

    results.sort(key=lambda x: x["start"])
    return results



def transcribe_audio(audio_path, model_name="small"):
    """
    Run Whisper transcription and return the full result (with segments).
    """
    print(f"Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name)

    print(f"Transcribing audio with Whisper: {audio_path} ...")
    result = model.transcribe(str(audio_path), verbose=False)
    return result


def assign_speakers_to_whisper_segments(whisper_segments, diarization_segments):
    """
    For each Whisper segment, find the speaker whose diarization segment
    overlaps it the most.
    """
    def best_speaker_for_interval(start, end):
        best_speaker = "UNKNOWN"
        best_overlap = 0.0

        for seg in diarization_segments:
            overlap = min(end, seg["end"]) - max(start, seg["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = seg["speaker"]

        return best_speaker

    speaker_segments = []
    for seg in whisper_segments:
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()

        speaker = best_speaker_for_interval(start, end)
        speaker_segments.append(
            {
                "start": start,
                "end": end,
                "speaker": speaker,
                "text": text,
            }
        )

    return speaker_segments


def format_time(seconds):
    """
    Convert seconds to [HH:MM:SS] format.
    """
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_speaker_transcript(audio_path, speaker_segments):
    """
    Group consecutive lines by speaker and write to a .speaker.txt file.
    """
    output_path = audio_path.with_suffix(".speaker.txt")
    lines = []

    current_speaker = None
    current_start = None
    current_end = None
    current_text_chunks = []

    for seg in speaker_segments:
        speaker = seg["speaker"]
        start = seg["start"]
        end = seg["end"]
        text = seg["text"]

        if current_speaker is None:
            # Start first block
            current_speaker = speaker
            current_start = start
            current_end = end
            current_text_chunks = [text]
        elif speaker == current_speaker:
            # Continue same speaker block
            current_end = end
            current_text_chunks.append(text)
        else:
            # Speaker changed -> flush previous block
            start_str = format_time(current_start)
            end_str = format_time(current_end)
            block_text = " ".join(current_text_chunks)
            lines.append(
                f"{current_speaker} [{start_str} - {end_str}]:\n{block_text}\n"
            )

            # Start new block
            current_speaker = speaker
            current_start = start
            current_end = end
            current_text_chunks = [text]

    # Flush last block
    if current_speaker is not None and current_text_chunks:
        start_str = format_time(current_start)
        end_str = format_time(current_end)
        block_text = " ".join(current_text_chunks)
        lines.append(
            f"{current_speaker} [{start_str} - {end_str}]:\n{block_text}\n"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"Speaker-labelled transcript written to: {output_path}")

def main():
    # Use CLI arg if provided, otherwise default to a specific file
    if len(sys.argv) >= 2:
        audio_path = Path(sys.argv[1])
    else:
        audio_path = Path("supervisor_meeting.aac")

    if not audio_path.exists():
        print(f"File not found: {audio_path.resolve()}")
        sys.exit(1)

    # 1) Load Falcon diarization engine
    engine = load_diarization_engine()

    try:
        # 2) Diarization (speaker detection)
        diarization_segments = diarize_speakers(audio_path, engine)

        # 3) Whisper transcription (with segment timestamps)
        whisper_result = transcribe_audio(audio_path, model_name="small")
        whisper_segments = whisper_result["segments"]

        # 4) Align Whisper text segments with speakers
        speaker_segments = assign_speakers_to_whisper_segments(
            whisper_segments, diarization_segments
        )

        # 5) Write combined speaker-labelled transcript
        write_speaker_transcript(audio_path, speaker_segments)
    finally:
        # Always release Falcon resources
        engine.delete()



if __name__ == "__main__":
    main()
