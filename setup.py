# -*- coding: utf-8 -*-
"""
Setup script for POT GPU
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="pot-gpu",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="PyTorch GPU implementation of Optimal Transport algorithms",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-repo/pot_gpu",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=6.0.0", "black", "flake8"],
        "gpu": ["torch>=1.9.0+cu111"],
    },
    keywords="optimal transport, gromov-wasserstein, pytorch, gpu, machine learning",
    project_urls={
        "Bug Reports": "https://github.com/your-repo/pot_gpu/issues",
        "Source": "https://github.com/your-repo/pot_gpu",
        "Documentation": "https://github.com/your-repo/pot_gpu/blob/main/README.md",
    },
)
