FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg-turbo8 \
    libpng16-16 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt \
    && conda clean -afy \
    && rm -rf /root/.cache/pip /tmp/* /var/tmp/*

COPY app.py /app/app.py
COPY pth /app/pth
COPY model_cache /app/model_cache
COPY Bclassify/model.py /app/Bclassify/model.py
COPY Diffusion_new_final/config.py /app/Diffusion_new_final/config.py
COPY Diffusion_new_final/diffusion.py /app/Diffusion_new_final/diffusion.py
COPY Diffusion_new_final/model.py /app/Diffusion_new_final/model.py
COPY Diffusion_new_final/modules.py /app/Diffusion_new_final/modules.py
COPY SwinLLIE/swinllie /app/SwinLLIE/swinllie
COPY Zero_DCE-LowLight/Zero-DCE/Zero-DCE_code/model.py /app/Zero_DCE-LowLight/Zero-DCE/Zero-DCE_code/model.py

EXPOSE 7860
CMD ["python", "app.py"]
