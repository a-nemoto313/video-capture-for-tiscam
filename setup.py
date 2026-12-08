from setuptools import setup

setup(
    name="MyVideoCapture",
    version="2.0.0",
    description="Capture images with IC Imaging Control 4",
    url="https://github.com/a-nemoto313/video-capture-for-tiscam",
    packages=["my_video_capture"],
    python_requires=">=3.8",
    install_requires=["imagingcontrol4>=1.6.0.3579,<2", "numpy"],
)
