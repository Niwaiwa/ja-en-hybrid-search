# OpenSearch 3.5.0 + analysis-sudachi 3.6.0.
# The plugin publishes one zip per exact engine version. 3.5.0 is the newest
# OpenSearch release covered by analysis-sudachi 3.6.0 (declared range: 3.0-3.5).
# analysis-sudachi 3.6.0 embeds Sudachi 0.8.0. The dictionary is not inside the
# plugin zip; SudachiDict core is pinned separately and copied to the path the
# plugin reads by default.

ARG OPENSEARCH_VERSION=3.5.0
FROM opensearchproject/opensearch:${OPENSEARCH_VERSION}

ARG OPENSEARCH_VERSION=3.5.0
ARG SUDACHI_PLUGIN_VERSION=3.6.0
# 20261015 and later use a "SudachiBinaryDic" header that Sudachi 0.8.0
# (bundled in analysis-sudachi 3.6.0) rejects as an invalid dictionary.
# 20260428 is the newest core zip whose header is still system-dict version 2.
ARG SUDACHI_DICT_VERSION=20260428

USER opensearch
RUN bin/opensearch-plugin install --batch \
    "https://github.com/WorksApplications/elasticsearch-sudachi/releases/download/v${SUDACHI_PLUGIN_VERSION}/opensearch-${OPENSEARCH_VERSION}-analysis-sudachi-${SUDACHI_PLUGIN_VERSION}.zip"

USER root
RUN curl -fsSL -o /tmp/sudachi-dict.zip \
      "https://github.com/WorksApplications/SudachiDict/releases/download/v${SUDACHI_DICT_VERSION}/sudachi-dictionary-${SUDACHI_DICT_VERSION}-core.zip" \
    && mkdir -p /usr/share/opensearch/config/sudachi /tmp/sudachi-dict \
    && (cd /tmp/sudachi-dict && jar xf /tmp/sudachi-dict.zip) \
    && cp "/tmp/sudachi-dict/sudachi-dictionary-${SUDACHI_DICT_VERSION}/system_core.dic" \
      /usr/share/opensearch/config/sudachi/system_core.dic \
    && test -s /usr/share/opensearch/config/sudachi/system_core.dic \
    && chown -R opensearch:opensearch /usr/share/opensearch/config/sudachi \
    && rm -rf /tmp/sudachi-dict.zip /tmp/sudachi-dict \
    && printf '\n# Demo image: boot when vm.max_map_count is below 262144.\nnode.store.allow_mmap: false\n' \
      >> /usr/share/opensearch/config/opensearch.yml

USER opensearch
