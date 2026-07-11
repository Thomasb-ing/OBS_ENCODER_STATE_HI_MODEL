from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="obs-encoder-state-hi-model",
    version="0.1.0",
    author="Thomas Binet",
    author_email="thomas.binet@safrangroup.com",
    description="HI Extrapolation Model",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="git@gitlab.sofa.snm.snecma:s623977/obs_encoder_state_hi_model.git",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.12",
    install_requires=[
        "numpy>=1.26",
        "pandas>=2.2",
        "PyYAML>=6.0",
        "joblib>=1.4",
        "tqdm>=4.66",
        "tensorboard>=2.18",
        "pyyaml",
        "omegaconf",
    ],
    extras_require={
        "torch": [
            "torch>=2.5",
        ],
        "parquet": [
            "pyarrow>=17.0",
        ],
        "dev": [
            "pytest>=8.0",
            "pytest-cov>=5.0",
            "black>=24.0",
            "ruff>=0.6",
            "ipykernel",
            "matplotlib",
            "scikit-learn>=1.4",
        ],
    },
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
)