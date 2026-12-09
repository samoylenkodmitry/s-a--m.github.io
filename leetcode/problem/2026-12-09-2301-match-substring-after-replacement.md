---
layout: leetcode-entry
title: "2301. Match Substring After Replacement"
permalink: "/leetcode/problem/2026-12-09-2301-match-substring-after-replacement/"
leetcode_ui: true
entry_slug: "2026-12-09-2301-match-substring-after-replacement"
---

[2301. Match Substring After Replacement](https://leetcode.com/problems/match-substring-after-replacement/solutions/8640246/kotlin-rust-by-samoylenkodmitry-re49/) hard
[substack](https://dmitriisamoilenko.substack.com/p/09122026-2301-match-substring-after?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/26AT71mXClM)

https://dmitrysamoylenko.com/leetcode/

![09.12.2026.webp](/assets/leetcode_daily_images/09.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1567

#### Problem TLDR

Substring in s after replacements

#### Intuition

Brute forcely check every substring fuzzy match

#### Approach

* use hashset of pairs or bitsets

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun matchReplacement(s: String, sub: String, m: Array<CharArray>)=
    m.map { it[0] to it[1] }.toSet().run {
        s.windowed(sub.length).any{ sub.zip(it).all{(a, b) -> a==b||a to b in this}}
    }
```
```rust
    pub fn match_replacement(s: String, sub: String, m: Vec<Vec<char>>) -> bool {
        let mut g=[0u128;128]; for v in m{g[v[0]as usize]|=1<<v[1]as u8}
        s.as_bytes().windows(sub.len()).any(|w|sub.bytes().zip(w).all(|(a,&b)|a==b||g[a as usize]>>b&1>0))
    }
```

