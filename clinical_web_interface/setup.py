"""
setup.py — Optional pip-installable package configuration for SurvBoost.

Allows installation with:
  pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name             = "survboost",
    version          = "1.0.0",
    author           = "Vamsi B.",
    author_email     = "",
    description      = "AI-Powered Two-Year Survival Prediction for Oral Cancer",
    long_description = long_description,
    long_description_content_type = "text/markdown",
    url              = "https://github.com/billuvamsi/SurvBoost",
    packages         = find_packages(exclude=["tests*", "scripts*", "docs*"]),
    python_requires  = ">=3.9",
    install_requires = [
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scikit-survival>=0.22.0",
        "torch>=2.0.0",
        "shap>=0.42.0",
        "joblib>=1.3.0",
        "flask>=2.3.0",
        "flask-cors>=4.0.0",
        "matplotlib>=3.7.0",
    ],
    extras_require   = {
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"],
    },
    classifiers      = [
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Healthcare Industry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords = "survival analysis oral cancer gradient boosting SHAP XAI flask",
    entry_points = {
        "console_scripts": [
            "survboost-serve=app:main",
        ],
    },
)
