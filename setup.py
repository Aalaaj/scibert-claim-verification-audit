"""Packaging for the code accompanying the claim-typing and claim-verification manuscript."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [l.strip() for l in fh if l.strip() and not l.startswith("#")]

setup(
    name="claim-typing-verification",
    version="1.0.0",
    author="Aalaa Mohammad Aljaddoaa",
    author_email="[your email]",
    description="SciBERT claim typing and claim-evidence verification for scientific literature",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/[your-user]/[repo-name]",
    packages=find_packages(include=["src", "src.*", "training", "training.*"]),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
)
