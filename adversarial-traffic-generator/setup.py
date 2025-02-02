import codecs
import os

from setuptools import find_packages, setup

with open("README.md", "r") as fh:
    long_description = fh.read()

install_requires = [
    "numpy==1.26.4",
    "pandas==2.2.1",
    "setuptools",
    "pyyaml==6.0.1",
    "joblib==1.3.2",
    "tensorflow==2.15.0.post1",
    "scikit-learn==1.4.1.post1",
    "xplique==1.3.3",
    "pyparsing==3.1.1",
    "pytest==8.0.2",
    "scipy==1.12.0",
    "seaborn",
]


def read(rel_path):
    here = os.path.abspath(os.path.dirname(__file__))
    with codecs.open(os.path.join(here, rel_path), "r", encoding="utf-8") as fp:
        return fp.read()


def get_version(rel_path):
    for line in read(rel_path).splitlines():
        if line.startswith("__version__"):
            delim = '"' if '"' in line else "'"
            return line.split(delim)[1]
    raise RuntimeError("Unable to find version string.")


setup(
    name="ronids",
    version=get_version("ronids/__init__.py"),
    description="Adversarial machine learning robustness evaluations for ML based N-IDS.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Paul Houssel",
    author_email="paul.houssel@ip-paris.fr",
    license="MIT",
    install_requires=install_requires,
    packages=find_packages(),
    include_package_data=True,
    entry_points={"console_scripts": ["ronids=ronids.__main__:main"]},
)
