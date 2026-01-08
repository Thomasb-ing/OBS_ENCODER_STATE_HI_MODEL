from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="obs-encoder-state-hi-model",
    version="0.1.0",
    author="Ton Nom",
    author_email="ton.email@example.com",
    description="HI Extrapolation Model",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="git@gitlab.sofa.snm.snecma:s623977/obs_encoder_state_hi_model.git",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.12",

    install_requires=[],
    extras_require={
    "torch": ["torch>=2.5"],
    }
    
    
    
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
