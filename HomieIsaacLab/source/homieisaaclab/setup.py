from setuptools import find_packages, setup

setup(
    name="homieisaaclab",
    version="0.1.0",
    description="HOMIE-style Isaac Lab training stack for G1 Inspire",
    author="OpenHomie",
    license="CC-BY-NC-SA-4.0",
    python_requires=">=3.10",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[],
)
