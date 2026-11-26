# Enterprise M0 image source

Frozen local base tag: zhixun-harness:v10-final
Frozen base image ID: sha256:d03f78571ea8645b016ba58da2d3dd76e9178b0c54cf8ae6d09b1ce6ddbabe19
Accepted M0 image ID: sha256:a8b5642d1ad3fe9babff17ed688acd5c0ac8c347f3c96c41538fb51c2a8822b3

The image uses frozen v10 plus planning retry compression (281c40e)
and per-file feature extraction reuse (d88bc9f).
It enables the existing v10 drift-triggered exploration.
The experience retrieval library is absent.

Verify the local base image ID before building:
    docker image inspect zhixun-harness:v10-final --format "{{.Id}}"
    docker build --platform linux/amd64 --pull=false --provenance=false --network none -t zhixun-harness:enterprise-m0 .
