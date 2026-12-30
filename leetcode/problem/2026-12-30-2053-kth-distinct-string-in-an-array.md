---
layout: leetcode-entry
title: "2053. Kth Distinct String in an Array"
permalink: "/leetcode/problem/2026-12-30-2053-kth-distinct-string-in-an-array/"
leetcode_ui: true
entry_slug: "2026-12-30-2053-kth-distinct-string-in-an-array"
---

[2053. Kth Distinct String in an Array](https://leetcode.com/problems/kth-distinct-string-in-an-array/solutions/8668038/kotlin-rust-by-samoylenkodmitry-ftez/) easy
[substack](https://dmitriisamoilenko.substack.com/publish/posts/detail/231590925/share-center)
[youtube](https://youtu.be/O-b6LXRDh4s)

https://dmitrysamoylenko.com/leetcode/

![30.12.2026.webp](/assets/leetcode_daily_images/30.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1588

#### Problem TLDR

k-th distinct

#### Intuition

Remove everything that is not duplicated

#### Approach

* read the description properly

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun kthDistinct(a: Array<String>, k: Int)=
    (a.filter{it!in a.map{it}-it}+a.map{""})[k-1]
```
```rust
    pub fn kth_distinct(a: Vec<String>, mut k: i32) -> String {
        for s in&a{if a.split(|t|t==s).count()<3{if k<2{return s.clone()}k-=1}}"".into()
    }
```

