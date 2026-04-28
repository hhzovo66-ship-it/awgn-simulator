from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO

app = FastAPI(title="无线信道仿真器", description="AWGN 信道仿真接口")

class AWGNRequest(BaseModel):
    signal: List[float] = Field(..., description="输入信号（实数数组）")
    snr_db: float = Field(..., description="信噪比，单位 dB")
    plot: bool = Field(False, description="是否返回波形图")

class AWGNResponse(BaseModel):
    noisy_signal: List[float]
    snr_linear: float
    signal_power: float
    noise_power: float
    image_base64: str = None

def awgn(signal: np.ndarray, snr_db: float):
    signal_power = np.mean(signal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power) * np.random.randn(len(signal))
    return signal + noise, signal_power, noise_power

def plot_signal(original: np.ndarray, noisy: np.ndarray, snr_db: float):
    plt.figure(figsize=(10, 4))
    plt.plot(original, label="Original", alpha=0.7)
    plt.plot(noisy, label=f"Noisy (SNR={snr_db} dB)", alpha=0.7)
    plt.legend()
    plt.title("AWGN Channel Simulation")
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    buf = BytesIO()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

@app.get("/")
def root():
    return {"message": "Wireless Channel Simulator API Started"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/awgn", response_model=AWGNResponse)
def simulate_awgn(req: AWGNRequest):
    try:
        signal_np = np.array(req.signal)
        noisy, sig_pow, noise_pow = awgn(signal_np, req.snr_db)
        response = AWGNResponse(
            noisy_signal=noisy.tolist(),
            snr_linear=10 ** (req.snr_db / 10),
            signal_power=float(sig_pow),
            noise_power=float(noise_pow)
        )
        if req.plot:
            img_base64 = plot_signal(signal_np, noisy, req.snr_db)
            response.image_base64 = img_base64
        return response
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
