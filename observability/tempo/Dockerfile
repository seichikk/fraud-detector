ARG TEMPO_VERSION=2.9.5
FROM busybox:1.37.0-musl AS busybox

FROM grafana/tempo:${TEMPO_VERSION}
COPY --from=busybox /bin/busybox /usr/local/bin/busybox
