from setuptools import find_packages, setup

setup(
    name="zip-fit",
    version="1.0.8",
    author="Elyas Obbad",
    author_email="eobbad@stanford.edu",
    description="Data Selection via Compression-Based Alignment",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/stair-lab/ZIP-FIT",
    project_urls={
        "PyPI": "https://pypi.org/project/zip-fit/",
        "Repository": "https://github.com/stair-lab/ZIP-FIT",
    },
    packages=find_packages(include=["zip_fit", "zip_fit.*"], exclude=["*.tests", "*.tests.*"]),
    python_requires=">=3.6",
    install_requires=[
        "numpy>=1.21.0",
        "lz4>=3.1.10",
        "datasets>=1.17.0",
    ],
    extras_require={
        "compression": [
            "zstandard",
            "brotli",
        ],
        "dev": [
            "pytest>=6.0",
            "flake8>=3.9",
            "black>=21.0",
            "mypy>=0.910",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Topic :: Software Development :: Libraries",
        "Topic :: Text Processing :: Linguistic",
        "Intended Audience :: Developers",
    ],
    keywords="data selection compression zip-fit nlp language models",
    include_package_data=True,
)
