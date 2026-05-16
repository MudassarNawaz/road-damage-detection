#!/usr/bin/env python
"""Setup configuration for Road Damage Detection project."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="road-damage-detection",
    version="1.0.0",
    author="Computer Vision Project",
    description="Road Damage Detection using progressive CV techniques (RDD2022)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/road-damage-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "rdd-demo=run_simple:main",
            "rdd-gui=gui_application:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
