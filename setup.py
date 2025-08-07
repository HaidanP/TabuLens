"""
Setup script for TabuLens: ML-Powered Tabular Insight Generator
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="tabulens",
    version="1.0.0",
    author="TabuLens Team",
    author_email="contact@tabulens.com",
    description="ML-Powered Tabular Insight Generator with Natural Language Explanations",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/TabuLens",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Data Scientists",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
        "jupyter": [
            "nbformat>=5.0",
            "ipywidgets>=8.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "tabulens-demo=examples.demo_classification:main",
        ],
    },
    include_package_data=True,
    package_data={
        "examples": ["*.csv", "*.ipynb"],
    },
    keywords=[
        "machine learning",
        "explainable ai",
        "tabular data",
        "shap",
        "lime",
        "natural language",
        "insights",
        "automl",
        "data science",
    ],
    project_urls={
        "Bug Reports": "https://github.com/your-username/TabuLens/issues",
        "Source": "https://github.com/your-username/TabuLens",
        "Documentation": "https://github.com/your-username/TabuLens/blob/main/README.md",
    },
)