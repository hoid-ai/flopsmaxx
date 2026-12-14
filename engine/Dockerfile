# One engine for one model. The base images are pinned by digest; no build arguments.
ARG CUDA_IMAGE=nvidia/cuda@sha256:f58bd7a0701fae3a2160f22e1d451b77b349bd9ef83dad76f5529aa413c149a8
ARG BASE_IMAGE=ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
FROM ${CUDA_IMAGE} AS cuda
# The libraries under their SONAMEs, as the engine and its convolution kernels load them.
RUN mkdir /cuda-runtime \
    && cp -L /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13 \
        /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.13 \
        /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13 /cuda-runtime/
FROM ${BASE_IMAGE} AS system
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /runtime/lib64 /runtime/usr/lib/x86_64-linux-gnu /runtime/usr/bin /runtime/etc/ssl/certs /runtime/tmp \
    && chmod 1777 /runtime/tmp \
    && cp -L /usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 /runtime/lib64/ \
    && cp -L /usr/lib/x86_64-linux-gnu/libc.so.6 /usr/lib/x86_64-linux-gnu/libm.so.6 \
        /usr/lib/x86_64-linux-gnu/libdl.so.2 /usr/lib/x86_64-linux-gnu/librt.so.1 \
        /usr/lib/x86_64-linux-gnu/libpthread.so.0 /usr/lib/x86_64-linux-gnu/libgcc_s.so.1 \
        /usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
        /runtime/usr/lib/x86_64-linux-gnu/ \
    && cp /usr/bin/sync /runtime/usr/bin/ \
    && cp /etc/ssl/certs/ca-certificates.crt /runtime/etc/ssl/certs/ \
    && printf 'hosts: files dns\n' > /runtime/etc/nsswitch.conf \
    && mkdir -p /runtime/usr/share/licenses \
    && for package in libc6 libgcc-s1 libstdc++6 coreutils ca-certificates; do \
        cp /usr/share/doc/$package/copyright /runtime/usr/share/licenses/$package; \
    done
FROM scratch
COPY --from=system /runtime/ /
COPY --from=cuda /cuda-runtime/ /opt/flopsmaxx/lib/
COPY flopsmaxx-engine /opt/flopsmaxx/flopsmaxx-engine
ENV PATH=/usr/bin LD_LIBRARY_PATH=/opt/flopsmaxx/lib:/usr/lib/x86_64-linux-gnu NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
CMD ["/opt/flopsmaxx/flopsmaxx-engine"]
