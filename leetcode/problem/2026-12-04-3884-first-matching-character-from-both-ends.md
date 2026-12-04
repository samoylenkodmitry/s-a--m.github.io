---
layout: leetcode-entry
title: "3884. First Matching Character From Both Ends"
permalink: "/leetcode/problem/2026-12-04-3884-first-matching-character-from-both-ends/"
leetcode_ui: true
entry_slug: "2026-12-04-3884-first-matching-character-from-both-ends"
---

[3884. First Matching Character From Both Ends](https://leetcode.com/problems/first-matching-character-from-both-ends/solutions/8634017/kotlin-rust-by-samoylenkodmitry-914n/) easy
[substack](https://dmitriisamoilenko.substack.com/p/04122026-3884-first-matching-character?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/CkI_-sjLR8Y)

https://dmitrysamoylenko.com/leetcode/

![04.12.2026.webp](/assets/leetcode_daily_images/04.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1562

#### Problem TLDR

Position of symmetrical equal char

#### Intuition

Can use .find operation

#### Approach

* or zip, make diff and indexOf(0)

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun firstMatchingIndex(s: String) =
    s.zip(s.reversed()){a,b->a-b}.indexOf(0)
```
```rust
    pub fn first_matching_index(s: String) -> i32 {
        s.bytes().zip(s.bytes().rev()).position(|(a,b)|a==b).unwrap_or(!0)as _
    }
```

