FROM flwr/superexec:1.39.0

WORKDIR /sklearnexample

# The containers only use the CPU: install the CPU build of PyTorch, without the
# several GB of CUDA libraries of the default one. It comes before copying
# pyproject.toml, so that a change of the run config does not download it again.
# Keep the version equal to the torch pin in pyproject.toml.
RUN python -m pip install --no-cache-dir torch==2.10.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml LICENSE ./
RUN sed -i 's/.*flwr\[simulation\].*//' pyproject.toml \
   && python -m pip install -U --no-cache-dir .

ENTRYPOINT ["flower-superexec"]