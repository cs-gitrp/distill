---
title: Distill
emoji: ⚗️
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Makes AI agents cheaper, and proves it first
---

The prototype server of [Distill](https://github.com/cs-gitrp/distill). It is a gateway, not a page: `/v1/health` says
whether it runs. It holds no data and accepts no calls until an app is set up.
