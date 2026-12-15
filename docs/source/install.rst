Installation
============

First, clone the uvex-lss repository to your local machine.

.. code-block:: bash

   git clone https://github.com/uvex-mission/uvex-lss.git 

...which will download the files into the uvex-lss directory.

.. code-block:: bash

   cd uvex-lss

Once this is complete, install the UVEX LSS Simulator:

.. code-block:: bash

   pip install .

This should make uvex_lss_sim importable anywhere. 

This UVEX LSS Simulator comes pre-installed with publicly-released UVEX response curves (managed in a separate internal repository). To install a different CALDB version as a UVEX team member, download the version you need from uvex_response and install the CALDB using:

.. code-block:: bash

   install_uvex_lss_caldb path/to/caldb/folder

The ETC will automatically use the most recent dated and versioned CALDB folder it can find in response_files, though a specific release can be referenced by its folder name should you need to reproduce past results. A list of publicly-available CALDBs can be found on the the `UVEX website <https://uvex.caltech.edu/page/uvex-etc>`_. You can also get a list of CALDBs that have been installed using:

.. code-block:: bash

   list_installed_uvex_lss_caldbs

