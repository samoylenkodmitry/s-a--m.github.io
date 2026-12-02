---
layout: leetcode-entry
title: "1202. Smallest String With Swaps"
permalink: "/leetcode/problem/2026-12-02-1202-smallest-string-with-swaps/"
leetcode_ui: true
entry_slug: "2026-12-02-1202-smallest-string-with-swaps"
---

[1202. Smallest String With Swaps](https://leetcode.com/problems/smallest-string-with-swaps/solutions/8631665/kotlin-rust-by-samoylenkodmitry-zn3g/) medium
[substack](https://dmitriisamoilenko.substack.com/p/02122026-1202-smallest-string-with?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/J-80bUqk_qc)

https://dmitrysamoylenko.com/leetcode/

![02.12.2026.webp](/assets/leetcode_daily_images/02.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1560

#### Problem TLDR

Sort string by swapping pairs

#### Intuition

Use Union-Find to find the islands. Sort islands individually.

#### Approach

* we can use BinaryHeap

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun smallestStringWithSwaps(s: String, p: List<List<Int>>) = CharArray(s.length).apply {
        val u = IntArray(s.length) { it }
        fun f(x: Int): Int = if (u[x] == x) x else f(u[x]).also { u[x] = it }
        for ((a, b) in p) u[f(a)] = f(b)
        for (v in u.indices.groupBy(::f).values) v.zip(v.map(s::get).sorted(), ::set)
    }.concatToString()
```
```rust
    pub fn smallest_string_with_swaps(s: String, p: Vec<Vec<i32>>) -> String {
        fn f(u: &mut [usize], x: usize) -> usize { if u[x] != x { u[x] = f(u, u[x]) } u[x] }
        let (mut u, mut h, b) = ((0..s.len()).collect_vec(), vec![BinaryHeap::new(); s.len()], s.as_bytes());
        for q in p { let (a, c) = (f(&mut u, q[0] as usize), f(&mut u, q[1] as usize)); u[a] = c }
        for i in 0..b.len() { h[f(&mut u, i)].push(!b[i]) }
        (0..b.len()).map(|i| !h[f(&mut u, i)].pop().unwrap() as char).collect()
    }
```

