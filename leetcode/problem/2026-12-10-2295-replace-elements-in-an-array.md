---
layout: leetcode-entry
title: "2295. Replace Elements in an Array"
permalink: "/leetcode/problem/2026-12-10-2295-replace-elements-in-an-array/"
leetcode_ui: true
entry_slug: "2026-12-10-2295-replace-elements-in-an-array"
---

[2295. Replace Elements in an Array](https://leetcode.com/problems/replace-elements-in-an-array/solutions/8641562/kotlin-rust-by-samoylenkodmitry-69vk/) medium
[substack](https://dmitriisamoilenko.substack.com/p/10122026-2295-replace-elements-in?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/QxH1nB4fos4)

https://dmitrysamoylenko.com/leetcode/

![10.12.2026.webp](/assets/leetcode_daily_images/10.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1568

#### Problem TLDR

Apply the replacements

#### Intuition

Associate number with index. Apply ops and maintain the mapping.
Another solution: compress mappings by going backwards, then a single final pass on the numbers applying the resulting map.

#### Approach

* can use array instead of hashmap

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun arrayChange(n: IntArray, o: Array<IntArray>)=IntArray(1000001){it}
    .let{m->for((f,t)in o.reversed())m[f]=m[t];n.map{m[it]}}
```
```rust
    pub fn array_change(mut n: Vec<i32>, o: Vec<Vec<i32>>) -> Vec<i32> {
        let mut m:HashMap<_,_>=HashMap::from_iter(n.iter().copied().zip(0..));
        for v in o{n[m[&v[0]]]=v[1];m.insert(v[1],m[&v[0]]);}n
    }
```

