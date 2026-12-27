---
title: Database connection pooling
tags: [database, performance]
area: work
---

Opening a new connection per request is expensive. Reuse a bounded pool and set a timeout for acquiring a connection so callers fail quickly when the pool is exhausted. Keep transactions short.
