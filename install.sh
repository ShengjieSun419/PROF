pip install "pip<24.1"
pip install "setuptools==65.5.0"
pip install "wheel==0.38.4"

# install packages for RL
pip install "numpy<2"
pip install cffi
pip install "Cython<3"
pip install lockfile
pip install "gym[mujoco]==0.18.3"
pip install "d4rl @ git+https://github.com/rail-berkeley/d4rl@master#egg=d4rl"
pip install torch==1.8.0+cu111 torchvision==0.9.0+cu111 torchaudio==0.8.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install coolname
pip install tensorboard
pip install imageio-ffmpeg

# install packages for textgrad
cd textgrad-main
pip install -e .
cd ..
pip install httpx[socks]
pip install matplotlib
pip install scikit-learn
