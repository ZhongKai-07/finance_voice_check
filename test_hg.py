
import whisperx
device = "cpu" 
audio_file = "call_record.wav"

# 1. 转写 (ASR) - 建议使用 large-v3 模型以保证中文精度
model = whisperx.load_model("large-v3", device, compute_type="float16")
audio = whisperx.load_audio(audio_file)
result = model.transcribe(audio, batch_size=16)

# 2. 对齐 (Alignment) - 这一步能让时间戳极度精准
model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
result_aligned = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

# 3. 说话人区分 (Diarization) - 调用 Pyannote
diarize_model = whisperx.DiarizationPipeline(use_auth_token="YOUR_HF_TOKEN", device=device)
diarize_segments = diarize_model(audio)
result_final = whisperx.assign_word_speakers(diarize_segments, result_aligned)

# 4. 输出结果
print(result_final["segments"]) 