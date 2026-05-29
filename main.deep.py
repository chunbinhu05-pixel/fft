import os
import torchaudio
from demucs import pretrained
import torch
from demucs.apply import apply_model

# 사용할 장치 설정
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Demucs 모델 불러오기
model = pretrained.get_model('mdx')
model.to(device)
model.eval()

# 오디오 파일 경로
audio_path = r"C:\Users\A\Music\transform\output.wav"
waveform, sample_rate = torchaudio.load(audio_path)

# 채널수 변환
if waveform.size(0) == 1:
    waveform = waveform.repeat(2, 1)

# 음성분리 수행
with torch.no_grad():
    sources = apply_model(model, waveform.unsqueeze(0).to(device)) 

# 분리된파일 담을 저장경로설정
output_dir = "C:\\Users\\A\\Music"
os.makedirs(output_dir, exist_ok=True)

#저장할수있게 다시 채널수 변환
sources = sources.squeeze(0)  # (4, 2, samples)로 변환
sources = sources.mean(dim=1)  # (4, samples) 형태로 변환

# 파일 저장 경로 설정
for source_name, source_waveform in zip(model.sources, sources):
    output_path = os.path.join(output_dir, f"{source_name}.wav")
    
    # 1차원 텐서를 2차원 텐서로 변환 (1, samples)
    if source_waveform.dim() == 1:
        source_waveform = source_waveform.unsqueeze(0)

    torchaudio.save(output_path, source_waveform, sample_rate)


#분리된파일과 원본파일 파동비교
import torch
import matplotlib.pyplot as plt

# 오디오 파일 경로 설정
audio_files = [
    r"C:\Users\A\Music\transform\output.wav",
    r"C:\Users\A\Music\drums.wav",
    r"C:\Users\A\Music\bass.wav",
    r"C:\Users\A\Music\other.wav",
    r"C:\Users\A\Music\vocals.wav"
]
file_names = ["Original", "Drums", "Bass", "Other", "Vocals"]

def calculate_fft(waveform, sample_rate):
    fft_result = torch.fft.fft(waveform)
    fft_magnitude = torch.abs(fft_result)
    freqs = torch.fft.fftfreq(waveform.size(0), 1 / sample_rate)
    return freqs[:len(freqs) // 2], fft_magnitude[:len(freqs) // 2]

# 스펙트럼을 그리기 위한 플롯 설정
plt.figure(figsize=(14, 8))
for idx, file_path in enumerate(audio_files):
    waveform, sample_rate = torchaudio.load(file_path)
    freqs, fft_magnitude = calculate_fft(waveform, sample_rate)
    plt.plot(freqs, fft_magnitude, label=file_names[idx])

plt.title("FFT Spectrum Comparison")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.legend()
plt.grid()
plt.show()