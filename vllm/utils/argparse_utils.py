from argparse import ArgumentParser

class FlexibleArgumentParser(ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        # Allow the backend to ignore unrecognized arguments instead of exiting
        known, unknown = self.parse_known_args(args, namespace)
        return known
