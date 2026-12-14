"""Bounded exact-stamp pairing for clouds derived from one RGB-D exposure."""
from collections import OrderedDict
import time


def stamp_ns(item):
    stamp=item['message'].header.stamp
    return int(stamp.sec)*1000000000+int(stamp.nanosec)


class CloudPairs:
    def __init__(self,capacity=12):
        self.queues={kind:OrderedDict() for kind in ('target','obstacles')}
        self.capacity=capacity;self.committed=-1

    def add(self,kind,item):
        stamp=stamp_ns(item)
        if 0<stamp<=self.committed:return
        queue=self.queues[kind];queue[stamp]=item
        while len(queue)>self.capacity:queue.popitem(last=False)

    def pop(self):
        now=time.monotonic()
        for queue in self.queues.values():
            for key in list(queue):
                if now-queue[key]['monotonic']>2:del queue[key]
        common=set(self.queues['target'])&set(self.queues['obstacles'])
        if not common:return None
        stamp=max(common)
        return {kind:queue.pop(stamp) for kind,queue in self.queues.items()}

    def commit(self,stamp):
        self.committed=stamp
        for queue in self.queues.values():
            for key in list(queue):
                if key<=stamp:del queue[key]

    def status(self):
        return {kind:dict(count=len(queue),latest_stamp_ns=max(queue) if queue else None)
                for kind,queue in self.queues.items()}
