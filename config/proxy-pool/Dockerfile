FROM alpine:3.21
RUN apk add --no-cache tor curl \
    && mkdir -p /var/lib/tor && chown tor:tor /var/lib/tor && chmod 700 /var/lib/tor
COPY torrc /etc/tor/torrc
USER tor
EXPOSE 9050 9051
ENTRYPOINT ["tor", "-f", "/etc/tor/torrc"]
