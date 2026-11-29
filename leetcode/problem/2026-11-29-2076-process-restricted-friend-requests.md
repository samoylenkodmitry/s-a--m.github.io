---
layout: leetcode-entry
title: "2076. Process Restricted Friend Requests"
permalink: "/leetcode/problem/2026-11-29-2076-process-restricted-friend-requests/"
leetcode_ui: true
entry_slug: "2026-11-29-2076-process-restricted-friend-requests"
---

[2076. Process Restricted Friend Requests](https://leetcode.com/problems/process-restricted-friend-requests/solutions/8628488/kotlin-rust-by-samoylenkodmitry-3xma/) hard
[substack](https://dmitriisamoilenko.substack.com/p/29112026-2076-process-restricted?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/dkclNlvEXCY)

https://dmitrysamoylenko.com/leetcode/

![29.11.2026.webp](/assets/leetcode_daily_images/29.11.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1557

#### Problem TLDR

Can friends connect without connecting enemies

#### Intuition

Use Union-Find to connect friends. Check each enemy pair before.

#### Approach

* we can use Quick-Find instead: store ids of groups directly, rewrite them in O(n)

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun friendRequests(n: Int, r: Array<IntArray>, q: Array<IntArray>)=IntArray(n){it}
    .let{u->q.map { (qa,qb) -> val a = u[qa]; val b = u[qb]
            a==b||r.all { (c, d) -> val rc = u[c]; val rd = u[d]
                (a != rc || b != rd) && (a != rd || b != rc)
            } && run{for (i in u.indices) if (u[i] == a) u[i] = b;true}
        }}
```
```rust
    pub fn friend_requests(n: i32, r: Vec<Vec<i32>>, q: Vec<Vec<i32>>) -> Vec<bool> {
        let mut u: Vec<_> = (0..n).collect();
        q.into_iter().map(|x| {
            let (a, b) = (u[x[0] as usize], u[x[1] as usize]);
            r.iter().all(|y| { let (c, d) = (u[y[0] as usize], u[y[1] as usize]); (a, b) != (c, d) && (a, b) != (d, c) })
                && { for v in &mut u { if *v == a { *v = b } } true }
        }).collect()
    }
```

